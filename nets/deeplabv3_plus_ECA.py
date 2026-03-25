import torch
import torch.nn as nn
import torch.nn.functional as F
from nets.xception import xception
from nets.mobilenetv2 import mobilenetv2

# -----------------------------------------#
#   导入单独抽离的 ECA 模块
# -----------------------------------------#
from nets.eca_module import ECA_Block


class MobileNetV2(nn.Module):
    def __init__(self, downsample_factor=8, pretrained=True, in_channels=3):  # 新增in_channels参数，默认3波段
        super(MobileNetV2, self).__init__()
        from functools import partial

        # 传递输入通道数给mobilenetv2模型
        model = mobilenetv2(pretrained, in_channels=in_channels)
        self.features = model.features[:-1]

        self.total_idx = len(self.features)
        self.down_idx = [2, 4, 7, 14]

        if downsample_factor == 8:
            for i in range(self.down_idx[-2], self.down_idx[-1]):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=4)
                )
        elif downsample_factor == 16:
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate // 2, dilate // 2)
                    m.padding = (dilate // 2, dilate // 2)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        # -----------------------------------------#
        #   魔改：提取更浅层的特征 (Stride=2)
        #   用于保留林业小斑块的几何边缘
        # -----------------------------------------#
        very_low_level_features = self.features[:2](x)

        # 提取原本的浅层特征 (Stride=4)
        low_level_features = self.features[2:4](very_low_level_features)

        # 提取深层特征
        x = self.features[4:](low_level_features)

        # 返回三个层级的特征
        return very_low_level_features, low_level_features, x

    # -----------------------------------------#


#   ASPP特征提取模块
#   利用不同膨胀率的膨胀卷积进行特征提取
# -----------------------------------------#
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        [b, c, row, col] = x.size()
        # -----------------------------------------#
        #   一共五个分支
        # -----------------------------------------#
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)
        # -----------------------------------------#
        #   第五个分支，全局平均池化+卷积
        # -----------------------------------------#
        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)

        # -----------------------------------------#
        #   将五个分支的内容堆叠起来
        #   然后1x1卷积整合特征。
        # -----------------------------------------#
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        result = self.conv_cat(feature_cat)
        return result


class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="mobilenet", pretrained=True, downsample_factor=16,
                 in_channels=3):  # 新增in_channels参数，默认3波段
        super(DeepLab, self).__init__()
        self.backbone_name = backbone  # 新增标志位，方便forward中判断网络类型

        if backbone == "xception":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,256]
            #   主干部分    [30,30,2048]
            # ----------------------------------#
            self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained,
                                     in_channels=in_channels)
            in_channels = 2048
            low_level_channels = 256
            very_low_level_channels = None
        elif backbone == "mobilenet":
            # ----------------------------------#
            #   魔改后获得三个特征层
            #   极浅层      [256,256,16]  (新增 Stride=2)
            #   浅层特征    [128,128,24]  (原 Stride=4)
            #   主干部分    [30,30,320]
            # ----------------------------------#
            self.backbone = MobileNetV2(downsample_factor=downsample_factor, pretrained=pretrained,
                                        in_channels=in_channels)
            in_channels = 320
            low_level_channels = 24
            very_low_level_channels = 16
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, xception.'.format(backbone))

        # -----------------------------------------#
        #   ASPP特征提取模块
        # -----------------------------------------#
        self.aspp = ASPP(dim_in=in_channels, dim_out=256, rate=16 // downsample_factor)

        # ----------------------------------#
        #   原版：Stride=4 浅层特征处理边
        # ----------------------------------#
        self.shortcut_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

        # ----------------------------------#
        #   魔改新增：Stride=2 浅层特征处理边 (双源融合)
        # ----------------------------------#
        if backbone == "mobilenet":
            # 将 16 通道的极浅层特征升维到 32
            self.shortcut_conv2 = nn.Sequential(
                nn.Conv2d(very_low_level_channels, 32, 1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True)
            )

            # ECA 通道注意力，处理 Stride=4融合后上采样(256) + Stride=2特征(32) = 288
            self.eca = ECA_Block(256 + 32)

            # 最终的 Stride=2 特征整合卷积
            self.cat_conv2 = nn.Sequential(
                nn.Conv2d(256 + 32, 256, 3, stride=1, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1)
            )
        else:
            # 兼容原版 Xception 的第二段卷积，以防你切换回 Xception 报错
            self.cat_conv2 = nn.Sequential(
                nn.Conv2d(256, 256, 3, stride=1, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1)
            )

        self.cls_conv = nn.Conv2d(256, num_classes, 1, stride=1)

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        # -----------------------------------------#
        #   获取不同层级的特征
        # -----------------------------------------#
        if self.backbone_name == "mobilenet":
            very_low_level_features, low_level_features, x = self.backbone(x)
        else:
            low_level_features, x = self.backbone(x)

        x = self.aspp(x)

        # ==========================================#
        #   第一级融合：在 Stride=4 尺度下进行
        # ==========================================#
        low_level_features = self.shortcut_conv(low_level_features)

        # 将加强特征边上采样到 Stride=4
        x = F.interpolate(x, size=(low_level_features.size(2), low_level_features.size(3)), mode='bilinear',
                          align_corners=True)
        # 拼接后利用卷积进行特征提取
        x = self.cat_conv(torch.cat((x, low_level_features), dim=1))

        # ==========================================#
        #   第二级融合 (创新点)：在 Stride=2 尺度下进行
        # ==========================================#
        if self.backbone_name == "mobilenet":
            very_low_level_features = self.shortcut_conv2(very_low_level_features)

            # 将初步融合特征，继续上采样到 Stride=2
            x = F.interpolate(x, size=(very_low_level_features.size(2), very_low_level_features.size(3)),
                              mode='bilinear', align_corners=True)

            # 拼接高分辨率的极浅层特征
            x = torch.cat((x, very_low_level_features), dim=1)

            # 利用 ECA 在多尺度特征中过滤噪声，自适应赋予小目标关键通道高权重
            x = self.eca(x)

            # 第二次融合卷积
            x = self.cat_conv2(x)
        else:
            # 如果是 xception，只补一个对应的卷积保持通道对齐
            x = self.cat_conv2(x)

        # ==========================================#
        #   分类输出与最后一次上采样 (恢复原图尺寸)
        # ==========================================#
        x = self.cls_conv(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        return x