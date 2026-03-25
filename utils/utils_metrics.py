import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from osgeo import gdal


def f_score(inputs, target, beta=1, smooth=1e-5, threshold=0.5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()

    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c), -1)
    temp_target = target.view(n, -1, ct)

    if temp_target.shape[-1] > c:
        temp_target = temp_target[..., :c]

    tp = torch.sum(temp_target * temp_inputs, axis=[0, 1])
    fp = torch.sum(temp_inputs, axis=[0, 1]) - tp
    fn = torch.sum(temp_target, axis=[0, 1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    score = torch.mean(score)
    return score


def fast_hist(a, b, n):
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k].astype(int), minlength=n ** 2).reshape(n, n)


def per_class_iu(hist):
    return np.diag(hist) / np.maximum((hist.sum(1) + hist.sum(0) - np.diag(hist)), 1)


def per_class_PA_Recall(hist):
    return np.diag(hist) / np.maximum(hist.sum(1), 1)


def compute_mIoU(gt_dir, pred_dir, png_name_list, num_classes, name_classes=None):
    # 打印类别数
    print('Num classes', num_classes)

    sample_name = png_name_list[0]
    if os.path.exists(os.path.join(gt_dir, sample_name + ".png")):
        gt_suffix = ".png"
    elif os.path.exists(os.path.join(gt_dir, sample_name + ".tif")):
        gt_suffix = ".tif"
    else:
        gt_suffix = ".png"

    if os.path.exists(os.path.join(pred_dir, sample_name + ".png")):
        pred_suffix = ".png"
    elif os.path.exists(os.path.join(pred_dir, sample_name + ".tif")):
        pred_suffix = ".tif"
    else:
        pred_suffix = ".png"

    # 【修改】不打印 "正在计算..." 这种废话了

    hist = np.zeros((num_classes, num_classes))
    gt_imgs = [os.path.join(gt_dir, x + gt_suffix) for x in png_name_list]
    pred_imgs = [os.path.join(pred_dir, x + pred_suffix) for x in png_name_list]

    for ind in range(len(gt_imgs)):
        pred = np.array(Image.open(pred_imgs[ind]))
        label = np.array(Image.open(gt_imgs[ind]))

        if len(label.shape) == 3: label = label[:, :, 0]
        if len(pred.shape) == 3: pred = pred[:, :, 0]

        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)

        # 【修改】移除了中间的 print(ind / len ...) 进度打印

    mIoUs = per_class_iu(hist)
    mPA = per_class_PA_Recall(hist)

    # 打印最终结果
    print('===> mIoU: ' + str(round(np.nanmean(mIoUs) * 100, 2)) + '; mPA: ' + str(round(np.nanmean(mPA) * 100, 2)))
    return mIoUs, mPA


def show_results(miou_out_path, hist, IoUs, PA_Recall, name_classes, tick_label_size=20):
    import pandas as pd
    if name_classes is None:
        name_classes = [str(i) for i in range(len(IoUs))]

    data = []
    for i, name in enumerate(name_classes):
        row = [name, str(round(IoUs[i] * 100, 2)), str(round(PA_Recall[i] * 100, 2))]
        data.append(row)

    data.append(["Mean", str(round(np.nanmean(IoUs) * 100, 2)), str(round(np.nanmean(PA_Recall) * 100, 2))])
    df = pd.DataFrame(data, columns=["Class Name", "IoU", "PA-Recall"])
    print('\n' + str(df))

    if miou_out_path is not None:
        if not os.path.exists(miou_out_path):
            os.makedirs(miou_out_path)
        df.to_csv(os.path.join(miou_out_path, "epoch_contrast.csv"), index=False)
    return df


def CE_Loss(inputs, target, cls_weights, num_classes=21):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()

    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    target = target.view(-1)

    loss = F.cross_entropy(inputs, target, weight=cls_weights, ignore_index=num_classes)
    return loss


def Focal_Loss(inputs, target, cls_weights, num_classes=21, alpha=0.5, gamma=2):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()

    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    target = target.view(-1)

    logpt = -F.cross_entropy(inputs, target, weight=cls_weights, ignore_index=num_classes, reduction='none')
    pt = torch.exp(logpt)
    if alpha is not None:
        logpt *= alpha
    loss = -((1 - pt) ** gamma) * logpt
    loss = loss.mean()
    return loss


def Dice_loss(inputs, target, beta=1, smooth=1e-5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()

    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c), -1)
    temp_target = target.view(n, -1, ct)

    if ct > c:
        temp_target = temp_target[..., :c]

    tp = torch.sum(temp_target * temp_inputs, axis=[0, 1])
    fp = torch.sum(temp_inputs, axis=[0, 1]) - tp
    fn = torch.sum(temp_target, axis=[0, 1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    dice_loss = 1 - torch.mean(score)
    return dice_loss