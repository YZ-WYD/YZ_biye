import os
import cv2
import numpy as np
import torch
from PIL import Image
from osgeo import gdal
from torch.utils.data.dataset import Dataset
from utils.utils import preprocess_input


class DeeplabDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, train, dataset_path, in_channels=4):
        super(DeeplabDataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train = train
        self.dataset_path = dataset_path
        self.in_channels = in_channels

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name = annotation_line.split()[0]

        img_path = os.path.join(self.dataset_path, "VOC2007", "TIFFImages", name + ".tif")
        label_path = os.path.join(self.dataset_path, "VOC2007", "SegmentationClass_TIF", name + ".tif")

        # 1. 读取图像（保留 Float32 精度，不转 uint8！）
        img_data, _ = self.read_tif(img_path)
        # 2. 读取标签（转为 PIL，因为标签是整数，PIL 处理 Nearest 插值最方便）
        label_data, _ = self.read_tif(label_path)
        label = Image.fromarray(label_data.squeeze().astype(np.uint8))

        # 校验尺寸
        if img_data.shape[:2] != label.size[::-1]:
            raise ValueError(f"尺寸不匹配: {name}")

        # -------------------------------------------------------#
        #   数据增强 (改用 Numpy/CV2 版本)
        # -------------------------------------------------------#
        img, label = self.get_random_data(img_data, label, self.input_shape, random=self.train)

        # -------------------------------------------------------#
        #   归一化 (调用 utils.py 中修改后的 preprocess_input)
        #   img 此时是 (H, W, C) 的 0-2 范围浮点数
        # -------------------------------------------------------#
        img = np.transpose(preprocess_input(img), [2, 0, 1])

        # -------------------------------------------------------#
        #   标签处理
        # -------------------------------------------------------#
        label = np.array(label)
        label[label == 255] = self.num_classes
        label[label >= self.num_classes] = self.num_classes

        # One-hot
        seg_labels = np.eye(self.num_classes + 1)[label.reshape([-1])]
        seg_labels = seg_labels.reshape((int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1))

        return img, label, seg_labels

    def read_tif(self, tif_path):
        dataset = gdal.Open(tif_path)
        if dataset is None:
            raise ValueError(f"无法读取TIFF: {tif_path}")
        try:
            band_count = dataset.RasterCount
            bands_data = []
            for i in range(1, band_count + 1):
                band = dataset.GetRasterBand(i)
                # 这里不转 uint8！保留原始数值 (0-2 float)
                band_data = band.ReadAsArray()
                bands_data.append(band_data)

            data = np.stack(bands_data, axis=-1)  # (H, W, C)
            geo_transform = dataset.GetGeoTransform()
            return data, geo_transform
        finally:
            del dataset

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a

    def get_random_data(self, image, label, input_shape, jitter=.3, random=True):
        """
        Numpy/CV2 版本的数据增强，完美支持 Float 图像
        """
        # image: numpy array (H, W, C) float
        # label: PIL Image (方便做 Nearest 插值)

        ih, iw = image.shape[:2]
        h, w = input_shape

        if not random:
            # 验证集：保持比例缩放 + 填充
            scale = min(w / iw, h / ih)
            nw = int(iw * scale)
            nh = int(ih * scale)
            dx = (w - nw) // 2
            dy = (h - nh) // 2

            # CV2 Resize 支持 float
            image_resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
            label_resized = label.resize((nw, nh), Image.NEAREST)

            # 创建背景：图像背景填 0 (或均值)，标签背景填忽略值 (255)
            new_image = np.zeros((h, w, self.in_channels), dtype=image.dtype)
            new_label = Image.new('L', (w, h), 255)  # 验证集边缘忽略

            new_image[dy:dy + nh, dx:dx + nw, :] = image_resized
            new_label.paste(label_resized, (dx, dy))

            return new_image, new_label

        # ---------------------------#
        #   训练集：几何增强
        # ---------------------------#
        # 1. 随机长宽比 & 缩放
        new_ar = iw / ih * self.rand(1 - jitter, 1 + jitter) / self.rand(1 - jitter, 1 + jitter)
        scale = self.rand(0.5, 2)
        if new_ar < 1:
            nh = int(scale * h)
            nw = int(nh * new_ar)
        else:
            nw = int(scale * w)
            nh = int(nw / new_ar)

        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
        label = label.resize((nw, nh), Image.NEAREST)

        # 2. 随机裁剪/填充
        dx = int(self.rand(0, w - nw))
        dy = int(self.rand(0, h - nh))

        new_image = np.zeros((h, w, self.in_channels), dtype=image.dtype)
        new_label = Image.new('L', (w, h), 255)  # 填充区域设为忽略

        # 计算粘贴区域（处理裁剪越界的情况）
        # 源图的截取范围
        src_x_start = max(0, -dx)
        src_y_start = max(0, -dy)
        src_x_end = min(nw, w - dx)
        src_y_end = min(nh, h - dy)

        # 目标图的粘贴范围
        dst_x_start = max(0, dx)
        dst_y_start = max(0, dy)
        dst_x_end = min(w, dx + nw)
        dst_y_end = min(h, dy + nh)

        if src_x_end > src_x_start and src_y_end > src_y_start:
            new_image[dst_y_start:dst_y_end, dst_x_start:dst_x_end, :] = image[src_y_start:src_y_end,
                                                                         src_x_start:src_x_end, :]
            # Label处理稍微麻烦点，因为是PIL，简单起见转numpy处理再转回，或者计算paste坐标
            # 为了对其，这里label也建议贴图，PIL paste支持负坐标会自动裁剪
            new_label.paste(label, (dx, dy))

        image = new_image
        label = new_label

        # 3. 随机翻转
        flip = self.rand() < .5
        if flip:
            image = cv2.flip(image, 1)  # 1是水平翻转
            label = label.transpose(Image.FLIP_LEFT_RIGHT)

        return image, label


def deeplab_dataset_collate(batch):
    images = []
    pngs = []
    seg_labels = []
    for img, png, labels in batch:
        images.append(img)
        pngs.append(png)
        seg_labels.append(labels)
    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    pngs = torch.from_numpy(np.array(pngs)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)
    return images, pngs, seg_labels