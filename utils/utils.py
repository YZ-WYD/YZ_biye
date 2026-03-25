import random
import cv2
import numpy as np
import torch
from PIL import Image


# ---------------------------------------------------------#
#   适配3/4波段图像：避免强制转为RGB，保持原波段模式
# ---------------------------------------------------------#
def cvtColor(image):
    if isinstance(image, np.ndarray):
        channel = image.shape[-1] if len(image.shape) == 3 else 1
        if channel in [3, 4]:
            return image
        else:
            return np.stack([image] * 3, axis=-1)
    elif isinstance(image, Image.Image):
        mode = image.mode
        if mode in ['RGB', 'RGBA']:
            return image
        else:
            return image.convert('RGB')
    else:
        raise TypeError("输入图像类型需为numpy数组（TIFF读取结果）或PIL.Image")


# ---------------------------------------------------#
#   适配3/4波段图像的resize
# ---------------------------------------------------#
def resize_image(image, size):
    if isinstance(image, Image.Image):
        iw, ih = image.size
        mode = image.mode
    elif isinstance(image, np.ndarray):
        ih, iw = image.shape[0], image.shape[1]
        channel = image.shape[-1]
        if channel == 3:
            mode = 'RGB'
        elif channel == 4:
            mode = 'RGBA'
        else:
            raise ValueError(f"仅支持3波段（RGB）或4波段（RGBA），当前：{channel}")
    else:
        raise TypeError("类型错误")

    target_w, target_h = size
    scale = min(target_w / iw, target_h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)

    if isinstance(image, Image.Image):
        resized_image = image.resize((nw, nh), Image.BICUBIC)
    else:
        # cv2.resize 支持 float 数据
        resized_image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)

    fill_color = (128, 128, 128) if mode == 'RGB' else (128, 128, 128, 128)

    if isinstance(image, Image.Image):
        new_image = Image.new(mode, size, fill_color)
        new_image.paste(resized_image, ((target_w - nw) // 2, (target_h - nh) // 2))
    else:
        # 针对 float 数据的背景填充 (填充0或者均值均可，这里保持逻辑一致填灰色，但在标准化后会被拉平)
        # 注意：如果是0-2范围的数据，直接填128可能太大。
        # 建议：对于Float数据，背景填充 0 可能更安全，或者填入你的 Mean 值。
        # 这里为了稳妥，我们填 0 (对于反射率数据，0通常代表背景/无数据)
        new_image = np.zeros((target_h, target_w, image.shape[-1]), dtype=image.dtype)

        y_offset = (target_h - nh) // 2
        x_offset = (target_w - nw) // 2
        new_image[y_offset:y_offset + nh, x_offset:x_offset + nw, :] = resized_image

    return new_image, nw, nh


# ---------------------------------------------------#
#   【重点修改】预处理：Z-Score 标准化
# ---------------------------------------------------#
def preprocess_input(image, mean=None, std=None):
    """
    输入: image (H, W, C) 浮点数组，范围 0-2
    操作: (image - mean) / std
    """
    image = image.astype('float32')

    # ---------------------------------------------------------#
    #   填入你计算好的 Mean 和 Std (RGBNIR 顺序)
    # ---------------------------------------------------------#
    if mean is None or std is None:
        mean = [0.0943468047983267, 0.1559835843403231, 0.1155367905951359, 0.6660171300172806]
        std = [0.06212991898892359, 0.09193522440327333, 0.11232785968075752, 0.32297480055116234]

    mean = np.array(mean).reshape(1, 1, -1)
    std = np.array(std).reshape(1, 1, -1)

    # 执行标准化：(x - u) / σ
    # 加上一个极小值 1e-6 防止除以 0
    image = (image - mean) / (std + 1e-6)

    return image


def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']


def seed_everything(seed=11):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id, rank, seed):
    worker_seed = rank + seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def show_config(**kwargs):
    print('=' * 70)
    print('                    训练配置参数                    ')
    print('=' * 70)
    print('|%25s | %40s|' % ('参数名称', '参数值'))
    print('-' * 70)
    for key, value in kwargs.items():
        print('|%25s | %40s|' % (str(key), str(value)))
    print('=' * 70)


def download_weights(backbone, model_dir="./model_data"):
    import os
    from torch.hub import load_state_dict_from_url
    download_urls = {
        'mobilenet': 'https://github.com/bubbliiiing/deeplabv3-plus-pytorch/releases/download/v1.0/mobilenet_v2.pth.tar',
        'xception': 'https://github.com/bubbliiiing/deeplabv3-plus-pytorch/releases/download/v1.0/xception_pytorch_imagenet.pth',
    }
    if backbone not in download_urls.keys():
        raise ValueError(f"仅支持'mobilenet'或'xception'主干网络，当前输入：{backbone}")
    os.makedirs(model_dir, exist_ok=True)
    url = download_urls[backbone]
    try:
        load_state_dict_from_url(url, model_dir, progress=True)
        print(f"\n✅ 成功下载{backbone}主干预训练权重到：{os.path.abspath(model_dir)}")
    except Exception as e:
        print(f"\n❌ 自动下载{backbone}权重失败：{str(e)}")
        print(f"👉 请手动访问链接下载：{url}")
        print(f"👉 下载后将文件放入 {os.path.abspath(model_dir)} 文件夹即可")