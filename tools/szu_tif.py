import os
import h5py
import numpy as np
import tifffile as tiff  # 专门用于保存多波段 TIF
from tqdm import tqdm

# ================= 1. 核心配置 (保持与你之前的一致) =================
# 1. HSI 原始数据 (v7.3 mat)
PATH_HSI_MAT = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\SZUTreeHSI_R2\data_band98.mat"
HSI_KEY = "hyperspectral_data_98bands"

# 2. 输出路径
OUTPUT_DIR = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\SZUTreeHSI_R2"
OUTPUT_NAME = "SZU_Tree_Full_RGBN.tif"

# 3. 波段选择 (人工修正版)
# R: 54, G: 30, B: 16, N: 80
BAND_INDICES = {
    "R": 54,  # Red
    "G": 30,  # Green
    "B": 16,  # Blue
    "N": 80  # NIR
}


# ===================================================================

def load_v73_hsi(path, key):
    """读取 v7.3 格式的 HSI 数据并转置"""
    print(f"📥 正在读取 HSI 数据 (h5py): {path}")
    if not os.path.exists(path):
        print(f"❌ 错误：找不到文件 {path}")
        exit()

    with h5py.File(path, 'r') as f:
        # HDF5 读取并不直接加载到内存，直到我们切片[:]
        print("   -> Reading into memory (可能会卡顿几秒)...")
        data = f[key][:]  # 原始形状通常是 (98, W, H) 或 (98, H, W)

    # 打印原始形状以便调试
    print(f"   -> 原始形状: {data.shape}")

    # 转置为 (H, W, Bands)
    # 根据你之前的经验，这里需要转置。通常 MATLAB v7.3 存出来是 (Bands, W, H)
    # 所以我们需要 transpose(2, 1, 0) 变成 (H, W, Bands)
    print("   -> Transposing dimensions to (H, W, C)...")
    data = data.transpose(2, 1, 0)
    return data


def normalize_band(band_data):
    """
    归一化 (2%-98% Stretch) -> uint8
    如果你想要保留原始 float 数值，可以跳过这一步，直接保存 float32 TIF
    但为了和 mask-r-cnn 训练数据保持一致，建议转为 uint8
    """
    print("   -> Calculating percentiles...")
    min_val = np.percentile(band_data, 2)
    max_val = np.percentile(band_data, 98)

    norm = np.clip(band_data, min_val, max_val)
    # 防止分母为 0
    norm = (norm - min_val) / (max_val - min_val + 1e-6) * 255.0
    return norm.astype(np.uint8)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 加载数据
    hsi_data = load_v73_hsi(PATH_HSI_MAT, HSI_KEY)
    H, W, C = hsi_data.shape
    print(f"✅ 数据加载完毕: Height={H}, Width={W}, Bands={C}")

    # 2. 提取 RGBN
    print("🎨 正在提取 RGBN 4波段并归一化...")
    b_idx = BAND_INDICES["B"]
    g_idx = BAND_INDICES["G"]
    r_idx = BAND_INDICES["R"]
    n_idx = BAND_INDICES["N"]

    # 分别提取并归一化
    print(f"   Processing Blue (Band {b_idx})...")
    band_b = normalize_band(hsi_data[:, :, b_idx])

    print(f"   Processing Green (Band {g_idx})...")
    band_g = normalize_band(hsi_data[:, :, g_idx])

    print(f"   Processing Red (Band {r_idx})...")
    band_r = normalize_band(hsi_data[:, :, r_idx])

    print(f"   Processing NIR (Band {n_idx})...")
    band_n = normalize_band(hsi_data[:, :, n_idx])

    # 释放原始大数据的内存
    del hsi_data
    print("   -> 释放原始数据内存")

    # 3. 组合
    print("📦 正在组合波段...")
    # 顺序: R, G, B, N (对应 Mask R-CNN 读取习惯)
    # 形状: (H, W, 4)
    rgbn_img = np.stack([band_r, band_g, band_b, band_n], axis=2)

    # 4. 保存
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    print(f"💾 正在保存全幅 TIF: {save_path}")

    # 使用 tifffile 保存，因为它对多波段支持最好
    # 参数 photometric='rgb' 只是提示，实际上 4 波段是多光谱
    tiff.imwrite(save_path, rgbn_img, photometric='rgb')

    print(f"\n✨ 成功！完整影像已保存。")
    print(f"   尺寸: {rgbn_img.shape}")
    print(f"   类型: {rgbn_img.dtype}")
    print(f"   路径: {save_path}")


if __name__ == "__main__":
    main()