import colorsys
import copy
import time
import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

# 尝试导入 GDAL
try:
    from osgeo import gdal
except ImportError:
    gdal = None

from nets.deeplabv3_plus_ECA import DeepLab
from utils.utils import cvtColor, preprocess_input, resize_image, show_config


# -----------------------------------------------------------------------------------#
#   DeepLabV3 推理类 (修复版)
# -----------------------------------------------------------------------------------#
class DeeplabV3(object):
    _defaults = {
        # -------------------------------------------------------------------#
        #   model_path: 指向 logs 下训练好的 best_miou_weights.pth
        # -------------------------------------------------------------------#
        "model_path": 'logs_deeplab/loss_2026_01_14_21_47_02/best_miou_weights.pth',
        # ----------------------------------------#
        #   num_classes: 你的类别数 (含背景)
        # ----------------------------------------#
        "num_classes": 4,
        # ----------------------------------------#
        #   backbone: mobilenet / xception
        # ----------------------------------------#
        "backbone": "mobilenet",
        # ----------------------------------------#
        #   in_channels: 输入波段数 (必须为 4)
        # ----------------------------------------#
        "in_channels": 4,
        # ----------------------------------------#
        #   input_shape: 输入图片的大小
        # ----------------------------------------#
        "input_shape": [512, 512],
        # ----------------------------------------#
        #   downsample_factor: 下采样倍数
        # ----------------------------------------#
        "downsample_factor": 16,
        # -------------------------------------------------#
        #   mix_type: 可视化混合模式
        # -------------------------------------------------#
        "mix_type": 1,
        # -------------------------------#
        #   cuda: 是否使用 GPU
        # -------------------------------#
        "cuda": True,
    }

    # ---------------------------------------------------#
    #   初始化
    # ---------------------------------------------------#
    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

        # 画板颜色设置
        if self.num_classes <= 21:
            self.colors = [(0, 0, 0), (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128), (128, 0, 128),
                           (0, 128, 128), (128, 128, 128), (64, 0, 0), (192, 0, 0), (64, 128, 0), (192, 128, 0),
                           (64, 0, 128), (192, 0, 128), (64, 128, 128), (192, 128, 128), (0, 64, 0), (128, 64, 0),
                           (0, 192, 0), (128, 192, 0), (0, 64, 128), (128, 64, 12)]
        else:
            hsv_tuples = [(x / self.num_classes, 1., 1.) for x in range(self.num_classes)]
            self.colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
            self.colors = list(map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), self.colors))

        self.generate()
        show_config(**self._defaults)

    # ---------------------------------------------------#
    #   载入模型 (含 module. 前缀自动修复)
    # ---------------------------------------------------#
    def generate(self, onnx=False):
        self.net = DeepLab(
            num_classes=self.num_classes,
            backbone=self.backbone,
            downsample_factor=self.downsample_factor,
            pretrained=False,
            in_channels=self.in_channels
        )

        device = torch.device('cuda' if torch.cuda.is_available() and self.cuda else 'cpu')

        print(f"Loading weights from {self.model_path}")
        try:
            state_dict = torch.load(self.model_path, map_location=device)
            new_state_dict = {}
            for k, v in state_dict.items():
                # 去除多卡训练产生的 'module.' 前缀
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            self.net.load_state_dict(new_state_dict)
        except Exception as e:
            print(f"Error loading weights: {e}")
            raise e

        self.net = self.net.eval()
        print(f'{self.model_path} Loaded Successfully.')

        if not onnx:
            if self.cuda and torch.cuda.is_available():
                self.net = nn.DataParallel(self.net)
                self.net = self.net.cuda()

    # ---------------------------------------------------#
    #   GDAL 读取 TIFF
    # ---------------------------------------------------#
    def read_tif(self, tif_path):
        if gdal is None:
            raise ImportError("GDAL not installed.")
        if not os.path.exists(tif_path):
            raise FileNotFoundError(f"File not found: {tif_path}")

        dataset = gdal.Open(tif_path, gdal.GA_ReadOnly)
        if dataset is None:
            raise ValueError(f"Unable to open: {tif_path}")

        try:
            band_count = dataset.RasterCount
            read_channels = min(band_count, self.in_channels)
            bands_data = []
            for i in range(1, read_channels + 1):
                band = dataset.GetRasterBand(i)
                band_data = band.ReadAsArray()
                bands_data.append(band_data)

            image_data = np.stack(bands_data, axis=-1)
            geo_transform = dataset.GetGeoTransform()
            projection = dataset.GetProjection()

            return image_data, geo_transform, projection

        finally:
            if dataset is not None:
                del dataset

    # ---------------------------------------------------#
    #   GDAL 保存 TIFF
    # ---------------------------------------------------#
    def save_tif_result(self, save_path, pred_label, geo_transform, projection):
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)
        height, width = pred_label.shape

        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(save_path, width, height, 1, gdal.GDT_Byte)

        if dataset is None:
            raise RuntimeError(f"Failed to create TIFF: {save_path}")

        try:
            dataset.SetGeoTransform(geo_transform)
            dataset.SetProjection(projection)
            band = dataset.GetRasterBand(1)
            band.WriteArray(pred_label.astype(np.uint8))
            band.FlushCache()
        finally:
            if dataset is not None:
                del dataset

    # ---------------------------------------------------#
    #   检测图片 (可视化用，非批量预测核心)
    # ---------------------------------------------------#
    def detect_image(self, input_data, count=False, name_classes=None, save_tif_path=None):
        geo_transform = None
        projection = None

        if isinstance(input_data, str) and input_data.lower().endswith('.tif'):
            image_data, geo_transform, projection = self.read_tif(input_data)
            orininal_h, orininal_w = image_data.shape[:2]
            image = self.numpy2pil(image_data)
        else:
            image = cvtColor(input_data)
            orininal_h, orininal_w = np.array(image).shape[:2]

        # 备份原图用于混合显示
        old_img = copy.deepcopy(image)

        # 预处理
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))

        if isinstance(image_data, Image.Image):
            image_data = np.array(image_data, np.float32)
        else:
            image_data = image_data.astype(np.float32)

        image_data = np.expand_dims(
            np.transpose(preprocess_input(image_data), (2, 0, 1)),
            axis=0
        )

        with torch.no_grad():
            images = torch.from_numpy(image_data).float()  # 强制 float32
            if self.cuda and torch.cuda.is_available():
                images = images.cuda()

            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()

            pr = pr[
                 int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)
                 ]

            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR)
            pred_label = pr.argmax(axis=-1).astype(np.uint8)

        # 可视化
        seg_img = np.reshape(
            np.array(self.colors, np.uint8)[np.reshape(pred_label, [-1])],
            [orininal_h, orininal_w, -1]
        )
        seg_img_pil = Image.fromarray(np.uint8(seg_img))

        if self.mix_type == 0:
            image = Image.blend(old_img.convert('RGBA'), seg_img_pil.convert('RGBA'), 0.7)
        elif self.mix_type == 1:
            image = seg_img_pil
        elif self.mix_type == 2:
            seg_mask = np.expand_dims(pred_label != 0, axis=-1)
            seg_img = (seg_mask * np.array(old_img, np.float32)).astype('uint8')
            image = Image.fromarray(np.uint8(seg_img))

        if save_tif_path and geo_transform:
            self.save_tif_result(save_tif_path, pred_label, geo_transform, projection)

        if geo_transform:
            return image, pred_label, geo_transform, projection
        else:
            return image, pred_label

    # ---------------------------------------------------#
    #   辅助: Numpy转PIL (支持RGBA)
    # ---------------------------------------------------#
    def numpy2pil(self, numpy_data):
        h, w, c = numpy_data.shape
        if numpy_data.dtype != np.uint8:
            vis_data = (numpy_data / (numpy_data.max() + 1e-6) * 255).astype(np.uint8)
        else:
            vis_data = numpy_data

        if c == 3:
            return Image.fromarray(vis_data, mode='RGB')
        elif c == 4:
            return Image.fromarray(vis_data, mode='RGBA')
        else:
            return Image.fromarray(vis_data[:, :, :3], mode='RGB')

    # ---------------------------------------------------#
    #   【修复版】核心预测逻辑 (支持 Numpy Array 输入)
    # ---------------------------------------------------#
    def get_miou_png(self, input_data):
        """
        input_data:
          - str: 文件路径
          - numpy.ndarray: (H, W, C) float32/uint8
        """
        # 1. 路径模式
        if isinstance(input_data, str) and input_data.lower().endswith('.tif'):
            image_data, _, _ = self.read_tif(input_data)
            image = image_data  # 保持 numpy 状态
            orininal_h, orininal_w = image_data.shape[:2]

        # 2. Numpy 模式 (predict.py 传进来的)
        elif isinstance(input_data, np.ndarray):
            image = input_data  # 保持 numpy
            orininal_h, orininal_w = image.shape[:2]

        # 3. 其他 (PIL 等)
        else:
            image = cvtColor(input_data)
            orininal_h, orininal_w = np.array(image).shape[:2]

        # 预处理：Resize
        image_data, nw, nh = resize_image(image, (self.input_shape[1], self.input_shape[0]))

        # 确保是 float32
        if isinstance(image_data, Image.Image):
            image_data = np.array(image_data, np.float32)
        else:
            image_data = image_data.astype(np.float32)

        # 归一化 (preprocess_input 内部执行 (x-mean)/std)
        # 注意：运算后可能会变成 float64
        image_data = np.expand_dims(
            np.transpose(preprocess_input(image_data), (2, 0, 1)),
            axis=0
        )

        with torch.no_grad():
            # 【核心修复】加上 .float()，强制转为 FloatTensor (32位)
            # 这解决了 RuntimeError: Input type (torch.cuda.DoubleTensor) ...
            images = torch.from_numpy(image_data).float()

            if self.cuda and torch.cuda.is_available():
                images = images.cuda()

            pr = self.net(images)[0]
            pr = F.softmax(pr.permute(1, 2, 0), dim=-1).cpu().numpy()

            # 还原尺寸
            pr = pr[
                 int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
                 int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)
                 ]
            pr = cv2.resize(pr, (orininal_w, orininal_h), interpolation=cv2.INTER_LINEAR)
            pred_label = pr.argmax(axis=-1).astype(np.uint8)

        return pred_label