import os
import cv2
import numpy as np
import random
from tqdm import tqdm

# ================= 配置区域 ================= #
voc_root = "../VOCdevkit/VOC2007"
train_txt_path = os.path.join(voc_root, "ImageSets/Segmentation/train.txt")
output_txt_path = os.path.join(voc_root, "ImageSets/Segmentation/train_aug.txt")

img_dir = os.path.join(voc_root, "TIFFImages")
label_dir = os.path.join(voc_root, "SegmentationClass_TIF")


# =========================================== #

def add_noise(image):
    """添加高斯噪声 (针对 0-2 范围的浮点数据)"""
    sigma = 0.02  # 噪声强度，根据你的数据范围(0-2)适当调整
    noise = np.random.normal(0, sigma, image.shape)
    noisy_img = image + noise
    # 截断负值，保持数据物理意义
    return np.clip(noisy_img, 0, None)


def adjust_brightness(image):
    """调整亮度 (线性缩放)"""
    # 随机因子 0.8 ~ 1.2
    factor = random.uniform(0.8, 1.2)
    return image * factor


def augment_image(image, label, name_prefix):
    """
    生成增强后的图片和标签列表
    策略：基础几何变换 -> 叠加光度变换
    """
    aug_data = []

    def _add(img, lbl, suffix):
        aug_data.append((img, lbl, f"{name_prefix}_{suffix}"))

    # 1. 定义基础几何变换 (Geometric)
    # 列表格式: (处理后的图, 处理后的标签, 后缀名)
    geo_list = []

    # A. 原图
    geo_list.append((image, label, "orig"))
    # B. 翻转
    geo_list.append((cv2.flip(image, 1), cv2.flip(label, 1), "flip_h"))
    geo_list.append((cv2.flip(image, 0), cv2.flip(label, 0), "flip_v"))
    # C. 旋转 (90/180/270)
    geo_list.append((cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(label, cv2.ROTATE_90_CLOCKWISE), "rot90"))
    geo_list.append((cv2.rotate(image, cv2.ROTATE_180), cv2.rotate(label, cv2.ROTATE_180), "rot180"))
    geo_list.append((cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                     cv2.rotate(label, cv2.ROTATE_90_COUNTERCLOCKWISE), "rot270"))

    # 2. 对每种几何形态，生成多种光度变体
    for g_img, g_lbl, g_suffix in geo_list:

        # --- 变体1: 仅保留几何变换 (除了原图本身) ---
        if g_suffix != "orig":
            _add(g_img, g_lbl, g_suffix)

        # --- 变体2: 几何 + 亮度增强 ---
        # 对原图和变换图都做
        b_img = adjust_brightness(g_img)
        _add(b_img, g_lbl, f"{g_suffix}_bright")

        # --- 变体3: 几何 + 噪声增强 ---
        n_img = add_noise(g_img)
        _add(n_img, g_lbl, f"{g_suffix}_noise")

    return aug_data


def main():
    print(f"开始增强 (几何+亮度+噪声)...")

    with open(train_txt_path, "r") as f:
        train_lines = f.read().splitlines()

    new_lines = train_lines.copy()  # 保留原始文件名

    count = 0
    for name in tqdm(train_lines):
        if not name.strip(): continue

        img_path = os.path.join(img_dir, name + ".tif")
        label_path = os.path.join(label_dir, name + ".tif")

        # 读取 (保留原始 float 精度)
        image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        label = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)

        if image is None: continue

        # 生成增强数据
        results = augment_image(image, label, name)

        for aug_img, aug_lbl, aug_name in results:
            save_img_path = os.path.join(img_dir, aug_name + ".tif")
            save_lbl_path = os.path.join(label_dir, aug_name + ".tif")

            # 保存
            cv2.imwrite(save_img_path, aug_img)
            cv2.imwrite(save_lbl_path, aug_lbl)

            new_lines.append(aug_name)
            count += 1

    # 保存列表
    with open(output_txt_path, "w") as f:
        f.write("\n".join(new_lines))

    print(f"\n✅ 增强完成！")
    print(f"原始训练集: {len(train_lines)}")
    print(f"新增图片数: {count}")
    print(f"当前总数: {len(new_lines)}")
    print(f"新列表: {output_txt_path}")


if __name__ == "__main__":
    main()