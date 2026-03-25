#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 txt 清单拷贝图片（无后缀→jpg）
"""
import os, shutil, tqdm

txt_path   = r"D:\yz\1_yz\deeplabv3-plus-pytorch-main\VOCdevkit\VOC2007\ImageSets\Segmentation\train.txt"          # 每行一个文件名，无后缀
src_dir    = r'D:\yz\1_yz\dataset\cocodataset\train2017'            # 源图片文件夹（jpg）
dst_dir    = r'D:\yz\1_yz\mask-rcnn-pytorch-master\datasets\coco\JPEGImages'          # 目标文件夹
ext        = '.jpg'                     # 如需 png 改成 .png

os.makedirs(dst_dir, exist_ok=True)

with open(txt_path, 'r', encoding='utf-8') as f:
    names = [line.strip() for line in f if line.strip()]

for name in tqdm.tqdm(names, desc='拷贝'):
    src = os.path.join(src_dir, name + ext)
    if not os.path.isfile(src):
        print(f'未找到: {src}')
        continue
    shutil.copy2(src, dst_dir)

print('完成！共拷贝', len(names), '张')