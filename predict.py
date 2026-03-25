#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepLabV3 4波段 GeoTIFF 预测脚本
修正点：
1. 读取 4 波段
2. 保留 float 数据精度（不转 uint8）
3. 弃用 PIL，全程 Numpy
"""
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

try:
    from osgeo import gdal
except ImportError:
    raise SystemExit("请安装 GDAL: conda install gdal")

from deeplab import DeeplabV3

# ========== 配置 ==========
MODEL_PATH = "logs_deeplab/loss_2026_01_14_21_47_02/best_miou_weights.pth"
IN_DIR = r"H:\gaofeng2020_yzq\dataset\test\img_tif_RGBN\test"
OUT_DIR = r"H:\gaofeng2020_yzq\dataset\test\img_tif_RGBN\result"
NUM_CLASSES = 4
IN_CHANS = 4  # 必须是 4
WIN = 512
STRIDE = 512  # 建议设为 WIN (无重叠滑窗) 或 256 (有重叠)
N_JOBS = 1  # 显存够大可增加
USE_CUDA = True
# ==========================

os.makedirs(OUT_DIR, exist_ok=True)

# 初始化模型
model = DeeplabV3(
    model_path=MODEL_PATH,
    num_classes=NUM_CLASSES,
    backbone="mobilenet",
    in_channels=IN_CHANS,
    input_shape=[WIN, WIN],
    downsample_factor=16,
    cuda=USE_CUDA
)
# 这一步非常重要，确保模型处于评估模式
model.net.eval()


# ------------------------------------------------------------------#
#   滑窗推理 (纯 Numpy 版)
# ------------------------------------------------------------------#
def slide_predict(img_array: np.ndarray, name: str):
    """
    img_array: (H, W, C) float32/float64
    """
    h, w = img_array.shape[:2]

    # 计算 Padding
    pad_r = (WIN - h % WIN) % WIN
    pad_c = (WIN - w % WIN) % WIN

    # 填充图像 (Reflect 填充边缘，防止黑边干扰)
    # ((top, bottom), (left, right), (channels, channels))
    img_pad = np.pad(img_array, ((0, pad_r), (0, pad_c), (0, 0)), 'reflect')

    # 结果容器 (单波段)
    out_pad = np.zeros((h + pad_r, w + pad_c), dtype=np.uint8)

    y_steps = list(range(0, h + pad_r, STRIDE))
    x_steps = list(range(0, w + pad_c, STRIDE))
    total_win = len(y_steps) * len(x_steps)

    # 进度条
    with tqdm(total=total_win, desc=f"{name}", unit="win", ncols=100, leave=False) as pbar:
        for y in y_steps:
            for x in x_steps:
                # 裁剪 Patch
                y1, y2 = y, min(y + WIN, h + pad_r)
                x1, x2 = x, min(x + WIN, w + pad_c)

                # 如果 Patch 大小不足 WIN (通常因为最后一块)，继续切满 WIN
                if y2 - y1 < WIN: y1 = y2 - WIN
                if x2 - x1 < WIN: x1 = x2 - WIN

                patch = img_pad[y1:y2, x1:x2]  # (512, 512, 4)

                # ==== 核心预测 ====
                # 直接传 Numpy 给 model，我们在 deeplab.py 里确认过它支持
                # get_miou_png 内部会做 preprocess_input (标准化)
                pred = model.get_miou_png(patch)
                # =================

                # 填充回去 (注意处理重叠区域，这里简单覆盖，严谨做法是加权融合)
                # 只有当 stride < win 时才涉及重叠问题，简单覆盖通常足够
                # 这里为了对齐坐标，只填回目标区域
                valid_y1 = max(0, y)
                valid_x1 = max(0, x)
                # 注意：这里逻辑简化了，如果 stride=win，直接赋值即可
                out_pad[y1:y2, x1:x2] = pred

                pbar.update(1)

    return out_pad[:h, :w]


# ------------------------------------------------------------------#
#   单文件处理流程
# ------------------------------------------------------------------#
def job(tif_path: Path, idx: int, total: int):
    name = f"[{idx}/{total}] {tif_path.name}"
    ds = None
    try:
        ds = gdal.Open(str(tif_path))
        if ds is None:
            raise ValueError("无法打开文件")

        if ds.RasterCount < IN_CHANS:
            raise ValueError(f"波段不足 {IN_CHANS} (实际: {ds.RasterCount})")

        # 1. 读取数据 (保留原始数值！)
        # 假设原始数据就是 0-2 浮点。如果是 uint16 (0-10000)，这里需要 /10000.0
        # 请根据你的实际情况调整下面的读取逻辑：
        bands = []
        for i in range(IN_CHANS):
            band = ds.GetRasterBand(i + 1).ReadAsArray()
            bands.append(band)

        img_data = np.stack(bands, axis=-1)  # (H, W, C)

        # 【重要检查】如果数据是 uint16 (如 0-65535 或 0-10000)，必须转为 float 并归一化到 0-2
        # 如果原始 tif 已经是 float 且范围是 0-2，则不需要动
        if img_data.dtype != np.float32 and img_data.dtype != np.float64:
            img_data = img_data.astype(np.float32)
            # 示例：如果是 Sentinel/Landsat 原始值(0-10000)，这里要除以10000
            # img_data = img_data / 10000.0

        # 2. 预测
        label = slide_predict(img_data, name)

        # 3. 保存结果
        out_tif = Path(OUT_DIR) / tif_path.relative_to(IN_DIR).with_name(
            tif_path.stem + "_pred.tif")
        out_tif.parent.mkdir(parents=True, exist_ok=True)

        driver = gdal.GetDriverByName("GTiff")
        out_ds = driver.Create(str(out_tif), ds.RasterXSize, ds.RasterYSize, 1,
                               gdal.GDT_Byte, options=["COMPRESS=LZW", "TILED=YES"])

        # 复制地理信息
        out_ds.SetProjection(ds.GetProjection())
        out_ds.SetGeoTransform(ds.GetGeoTransform())

        out_band = out_ds.GetRasterBand(1)
        out_band.WriteArray(label)
        out_band.SetNoDataValue(255)  # 设置背景值

        # 释放资源
        out_band.FlushCache()
        out_ds = None
        ds = None

    except Exception as e:
        print(f"❌ 失败：{name}  {e}")
        import traceback
        traceback.print_exc()


# ------------------------------------------------------------------#
#   入口
# ------------------------------------------------------------------#
if __name__ == "__main__":
    tif_list = sorted(Path(IN_DIR).rglob("*.tif"))
    if not tif_list:
        raise FileNotFoundError(f"{IN_DIR} 下未找到 .tif")

    print(f"开始处理 {len(tif_list)} 个文件...")

    if N_JOBS == 1:
        for idx, t in enumerate(tif_list, 1):
            job(t, idx, len(tif_list))
    else:
        # 多进程处理 (注意显存是否够用)
        from joblib import Parallel, delayed

        Parallel(n_jobs=N_JOBS, backend="threading")(
            delayed(job)(t, idx, len(tif_list)) for idx, t in enumerate(tif_list, 1)
        )

    print(f"✅ 全部完成 → {OUT_DIR}")