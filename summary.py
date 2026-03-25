# *************************************** #
#  summary.py  —— 3/4 波段通用版
# *************************************** #
import torch
from thop import clever_format, profile
from torchsummary import summary

from nets.deeplabv3_plus_ECA import DeepLab

if __name__ == "__main__":
    # --------------------------- 可修改区域 ---------------------------#
    input_shape     = [512, 512]
    num_classes     = 21
    backbone        = 'mobilenet'          # 'mobilenet' or 'xception'
    in_channels     = 4                    # 关键：3 或 4
    # ----------------------------------------------------------------#

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = DeepLab(num_classes=num_classes,
                     backbone=backbone,
                     downsample_factor=16,
                     in_channels=in_channels,   # 传进去
                     pretrained=False).to(device)

    # -------------- ① torchsummary 可视化 --------------#
    summary(model, (in_channels, input_shape[0], input_shape[1]))

    # -------------- ② thop 计算 GFLOPs / Params --------------#
    dummy_input = torch.randn(1, in_channels, input_shape[0], input_shape[1]).to(device)
    flops, params = profile(model, (dummy_input,), verbose=False)
    # *2 表示把卷积的乘法、加法都计入运算量（参考 YOLOX）
    flops *= 2
    flops, params = clever_format([flops, params], "%.3f")
    print(f'Total GFLOPs : {flops}')
    print(f'Total params : {params}')