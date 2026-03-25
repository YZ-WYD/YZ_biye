# 文件路径：nets/eca_module.py
import math
import torch
import torch.nn as nn


class ECA_Block(nn.Module):
    """
    高效通道注意力机制 (Efficient Channel Attention)
    不降维的局部跨通道交互
    """

    def __init__(self, channels, b=1, gamma=2):
        super(ECA_Block, self).__init__()
        # 根据输入通道数自适应计算一维卷积的核大小 k
        t = int(abs((math.log(channels, 2) + b) / gamma))
        k = t if t % 2 else t + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 一维卷积，实现无降维的跨通道信息交互
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()

        # 全局平均池化
        y = self.avg_pool(x)  # shape: [b, c, 1, 1]

        # 维度变换以适应 Conv1d: [b, 1, c]
        y = y.view(b, 1, c)
        y = self.conv(y)

        # 恢复维度: [b, c, 1, 1]
        y = y.view(b, c, 1, 1)

        # 归一化后与原特征图相乘
        return x * self.sigmoid(y).expand_as(x)