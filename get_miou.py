import os
import numpy as np  # 新增：导入numpy并别名np
from osgeo import gdal
from tqdm import tqdm

from deeplab import DeeplabV3
from utils.utils_metrics import compute_mIoU, show_results

'''
进行指标评估需要注意以下几点：
1、该文件生成的预测结果为单波段TIFF（类别索引），直接查看为灰度图，属于正常现象。
2、默认使用验证集计算mIoU，如需单独划分测试集，需修改ImageSets/Segmentation中的文件。
3、确保标签和图像的格式、波段数与训练时一致（3/4波段TIFF）。
'''
if __name__ == "__main__":
    # ---------------------------------------------------------------------------#
    #   miou_mode用于指定评估流程：
    #   0: 完整流程（生成预测结果+计算mIoU）
    #   1: 仅生成预测结果
    #   2: 仅计算mIoU（需已存在预测结果）
    # ---------------------------------------------------------------------------#
    miou_mode = 0
    # ------------------------------#
    #   类别数量+1（含背景）
    # ------------------------------#
    num_classes = 6
    # --------------------------------------------#
    #   类别名称列表，需与训练时一致
    # --------------------------------------------#
    # name_classes = [
    #     "Open Water",  # 0  背景/未标注
    #     "Perennial Ice/Snow",  # 1  水体
    #     "Developed, Open Space",  # 2  树冠/森林
    #     "Developed, Low Intensity",  # 3  低矮植被/草地
    #     "Developed, Medium Intensity",  # 4  裸地
    #     "Developed, High Intensity",  # 5  不透水面-其他
    #     "Barren Land",  # 6  不透水面-道路
    #     "Deciduous Forest",  # 7 不透水面-车道
    #     "Evergreen Forest",  # 8  不透水面-停车场
    #     "Mixed Forest",  # 9 不透水面-人行道
    #     "Shrub/Scrub",  # 10 不透水面-铁路
    #     "Grassland/Herbaceous",  # 11 不透水面-桥梁
    #     "Pasture/Hay",  # 12 不透水面-跑道
    #     "Cultivated Crops",  # 13 农业用地
    #     "Woody Wetlands",  # 14 木本湿地
    #     "Emergent Herbaceous Wetlands"
    # ]
    name_classes = [
        "Grass",  # 0  背景/未标注
        "Forest",  # 1  水体
        "Bare",  # 2  树冠/森林
        "Farmland",  # 3  低矮植被/草地
        "Imprevious",  # 4  裸地
        "Water",  # 5  不透水面-其他

    ]
    # -------------------------------------------------------#
    #   数据集路径配置
    # -------------------------------------------------------#
    VOCdevkit_path = 'VOCdevkit'  # 数据集根目录
    # 图像目录（TIFF格式）
    image_dir = os.path.join(VOCdevkit_path, "VOC2007/TIFFImages/")  # 原JPEGImages改为TIFFImages
    # 标签目录（单波段TIFF格式）
    gt_dir = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass_TIF/")  # 原标签目录改为TIFF版本
    # 结果输出目录
    miou_out_path = "miou_out"
    pred_dir = os.path.join(miou_out_path, 'detection-results')  # 预测结果保存目录（单波段TIFF）

    # ------------------------------#
    #   模型参数配置（需与训练一致）
    # ------------------------------#
    model_config = {
        "model_path": 'logs/best_epoch_weights.pth',  # 模型权重路径
        "num_classes": num_classes,
        "backbone": "mobilenet",  # 主干网络，与训练一致
        "in_channels": 3,  # 输入波段数（3或4，与训练一致）
        "input_shape": [512, 512],  # 输入尺寸，与训练一致
        "downsample_factor": 16,  # 下采样倍数，与训练一致
        "cuda": True  # 是否使用GPU
    }

    # -------------------------------------------------------#
    #   生成预测结果（TIFF格式）
    # -------------------------------------------------------#
    if miou_mode == 0 or miou_mode == 1:
        if not os.path.exists(pred_dir):
            os.makedirs(pred_dir)

        print("加载模型中...")
        deeplab = DeeplabV3(**model_config)  # 传入模型配置
        print("模型加载完成。")

        print("开始生成预测结果...")
        # 读取验证集图像ID列表
        image_ids = open(
            os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt"),
            'r'
        ).read().splitlines()

        for image_id in tqdm(image_ids):
            # 构建TIFF图像路径
            image_path = os.path.join(image_dir, f"{image_id}.tif")
            # 读取TIFF图像并生成预测标签（单波段类别索引）
            # 使用get_miou_png函数，内部已适配TIFF输入
            pred_label = deeplab.get_miou_png(image_path)
            # 保存预测结果为单波段TIFF（与标签格式一致）
            pred_save_path = os.path.join(pred_dir, f"{image_id}.tif")
            # 转换为numpy数组后用GDAL保存（确保为单波段uint8格式）
            pred_np = np.array(pred_label, dtype=np.uint8)
            # 保存为TIFF（复用之前实现的保存逻辑）
            deeplab.save_tif_result(
                save_path=pred_save_path,
                pred_label=pred_np,
                # 对于评估，地理信息不重要，用默认值即可
                geo_transform=(0, 1, 0, 0, 0, -1),
                projection=""
            )
        print("预测结果生成完成，保存至：", pred_dir)

    # -------------------------------------------------------#
    #   计算mIoU（支持TIFF格式标签和预测结果）
    # -------------------------------------------------------#
    if miou_mode == 0 or miou_mode == 2:
        print("开始计算mIoU...")
        # 调用修改后的compute_mIoU，已支持TIFF格式
        hist, IoUs, PA_Recall, Precision = compute_mIoU(
            gt_dir=gt_dir,
            pred_dir=pred_dir,
            png_name_list=image_ids,  # 注意：变量名保留png_name_list但实际处理TIFF
            num_classes=num_classes,
            name_classes=name_classes
        )
        print("mIoU计算完成。")
        # 保存评估结果（混淆矩阵、指标图等）
        show_results(
            miou_out_path=miou_out_path,
            hist=hist,
            IoUs=IoUs,
            PA_Recall=PA_Recall,
            Precision=Precision,
            name_classes=name_classes
        )
