import os
import cv2
import numpy as np
import h5py
import tifffile as tiff
from tqdm import tqdm

# ================= 配置区域 =================
# 1. 高分 RGB 影像路径 (请修改为你真实的 RGB tif/png 路径)
# 注意：确保这张图是 8080x4888 的
PATH_HIGHRES_RGB = r"D:\yz\1_yz\dataset\SZUTreeData2.0\RGB_8080.tif"

# 2. 低分 HSI 数据路径 (v7.3 mat)
PATH_HSI_MAT = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\SZUTreeHSI_R2\data_band98.mat"
HSI_KEY = "hyperspectral_data_98bands"

# 3. 输出路径
OUTPUT_DIR = r"datasets/szu_HighRes_RGBN"
OUTPUT_NAME = "SZU_HighRes_Fused.tif"

# 4. NIR 波段索引 (800nm)
NIR_INDEX = 80


# ===========================================

def load_v73_nir(path, key, band_idx):
    """只读取 HSI 中的 NIR 波段"""
    print(f"📥 读取 HSI 数据 (提取第 {band_idx} 波段)...")
    with h5py.File(path, 'r') as f:
        # HDF5 通常是 (Bands, W, H) 或 (Bands, H, W)，根据你之前的代码
        # 我们只读取这一个切片，减少内存占用
        # 假设数据结构是 f[key][band_idx, :, :]
        nir_data = f[key][band_idx, :, :]

        # 之前发现需要转置 (H, W)
    print("   -> 转置 NIR 维度...")
    nir_data = nir_data.transpose(1, 0)
    return nir_data


def normalize_u8(data):
    """归一化到 0-255"""
    p2, p98 = np.percentile(data, 2), np.percentile(data, 98)
    norm = np.clip(data, p2, p98)
    norm = (norm - p2) / (p98 - p2 + 1e-6) * 255.0
    return norm.astype(np.uint8)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 读取高分 RGB
    print(f"📸 读取高分 RGB: {PATH_HIGHRES_RGB}")
    img_rgb = cv2.imread(PATH_HIGHRES_RGB, cv2.IMREAD_UNCHANGED)  # (8080, 4888, 3)

    # 检查是否读到了
    if img_rgb is None:
        print("❌ 错误：无法读取 RGB 影像，请检查路径！")
        return

    # 确保是 RGB (OpenCV 默认是 BGR)
    img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)

    h_high, w_high = img_rgb.shape[:2]
    print(f"   -> RGB 尺寸: {w_high} x {h_high}")

    # 2. 读取低分 NIR
    img_nir_raw = load_v73_nir(PATH_HSI_MAT, HSI_KEY, NIR_INDEX)
    h_low, w_low = img_nir_raw.shape
    print(f"   -> HSI NIR 尺寸: {w_low} x {h_low}")

    # 3. 归一化 NIR
    print("⚖️ 归一化 NIR...")
    img_nir_u8 = normalize_u8(img_nir_raw)

    # 4. 【核心步骤】放大 NIR 到 RGB 尺寸
    print(f"🔍 放大 NIR ({w_low}x{h_low} -> {w_high}x{h_high})...")
    # INTER_LINEAR (双线性插值) 或者 INTER_CUBIC (三次样条) 都可以
    img_nir_resized = cv2.resize(img_nir_u8, (w_high, h_high), interpolation=cv2.INTER_LINEAR)

    # 5. 堆叠 (Stack)
    print("📦 合并通道 (R, G, B, N)...")
    # 分离 RGB
    r = img_rgb[:, :, 0]
    g = img_rgb[:, :, 1]
    b = img_rgb[:, :, 2]

    # 组合
    img_final = np.stack([r, g, b, img_nir_resized], axis=2)

    # 6. 保存
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    print(f"💾 保存结果: {save_path}")
    tiff.imwrite(save_path, img_final, photometric='rgb')

    print("✨ 处理完成！你现在拥有一张 8000像素级的 4波段影像了！")


if __name__ == "__main__":
    main()