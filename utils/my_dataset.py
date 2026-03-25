import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch

# ===== 1. 标签映射表（根据你的实际类别改） =====
LABEL_MAP = {           # 原始值 -> 训练 id
    0: 255,             # 背景/ nodata → ignore
    1: 0,               # 森林
    2: 1,               # 草地
    3: 2,               # 裸地
    4: 3,               # 农田
    5: 4,               # 不透水面
    6: 5,               # 水体
    128: 255            # LR 产物常见 128 → ignore
}
# 快速查询数组：255 以外为训练 id
_LUT = np.zeros(256, dtype=np.uint8)
for k, v in LABEL_MAP.items():
    _LUT[k] = v


def label_map(mask):
    """单通道 PIL / np → 训练 id，255 忽略"""
    return _LUT[mask]


# ===== 2. 数据集 =====
class FolderDataset(Dataset):
    def __init__(self, img_dir, lbl_dir, in_channels=3, input_shape=(224, 224),
                 train=True, seed=1234):
        self.img_dir, self.lbl_dir = img_dir, lbl_dir
        self.in_channels = in_channels
        self.input_shape = input_shape
        self.train = train

        # 文件列表（同名即可）
        self.ids = sorted([f[:-4] for f in os.listdir(img_dir) if f.lower().endswith(('.tif', '.tiff'))])
        assert len(self.ids) > 0, "未发现 .tif 图像"
        # 固定打乱顺序（训练/验证一致）
        rng = np.random.default_rng(seed)
        rng.shuffle(self.ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        img_path = os.path.join(self.img_dir, name + '.tif')
        lbl_path = os.path.join(self.lbl_dir, name + '.tif')

        # 读图：支持 3/4 波段
        img = self._read_tif(img_path)           # H W C  uint8
        lbl = self._read_tif(lbl_path, label=True)  # H W    uint8

        # 同步 resize → 224
        img, lbl = self._resize(img, lbl)

        # 仅训练模式做翻转
        if self.train and torch.rand(1).item() < 0.5:
            img = np.fliplr(img)
            lbl = np.fliplr(lbl)

        # 归一化：裸 /255
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))          # HWC → CHW

        # 标签映射
        lbl = label_map(lbl)                        # 255 忽略
        return torch.from_numpy(img), torch.from_numpy(lbl).long()

    # ------- 小工具 -------
    def _read_tif(self, path, label=False):
        from osgeo import gdal
        ds = gdal.Open(path)
        if ds is None:
            raise ValueError(f"无法打开 {path}")
        band_num = 1 if label else ds.RasterCount
        if band_num == 1:
            arr = ds.GetRasterBand(1).ReadAsArray()
        else:
            arr = np.stack([ds.GetRasterBand(i+1).ReadAsArray() for i in range(band_num)], axis=-1)
        del ds
        return arr

    def _resize(self, img, lbl):
        # 等比例 + 灰条 → 224×224
        import cv2
        h, w = img.shape[:2]
        scale = min(224 / h, 224 / w)
        nh, nw = int(h * scale), int(w * scale)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
        lbl = cv2.resize(lbl, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # 灰条
        top = (224 - nh) // 2
        bottom = 224 - nh - top
        left = (224 - nw) // 2
        right = 224 - nw - left
        if self.in_channels == 3:
            img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                     cv2.BORDER_CONSTANT, value=(128, 128, 128))
        else:  # 4 波段
            img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                     cv2.BORDER_CONSTANT, value=(128, 128, 128, 128))
        lbl = cv2.copyMakeBorder(lbl, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=255)  # 255 忽略
        return img, lbl