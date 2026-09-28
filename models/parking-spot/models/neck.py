"""
FPN Neck — 多尺度特征金字塔融合。

融合 backbone 输出的多尺度特征，生成统一的特征图供后续模块使用。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class FPNNeck(nn.Module):
    """Feature Pyramid Network for multi-scale fusion.

    Fuses features from multiple backbone stages into a single
    high-resolution feature map.

    Args:
        in_channels_list: 每层输入的通道数列表。
        out_channels: 输出通道数。
    """

    def __init__(self, in_channels_list=None, out_channels=256):
        super().__init__()
        if in_channels_list is None:
            in_channels_list = [64, 128, 256, 512]

        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()

        for in_ch in in_channels_list:
            lateral = nn.Conv2d(in_ch, out_channels, 1, bias=False)
            output = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            self.lateral_convs.append(lateral)
            self.output_convs.append(output)

        self.out_channels = out_channels

    def forward(self, features):
        """Fuse multi-scale features via FPN top-down pathway.

        Args:
            features: List of feature maps [c1, c2, c3, c4] at strides [4, 8, 16, 32].

        Returns:
            Fused feature map at stride 4, shape [B, out_channels, H/4, W/4].
        """
        # Build lateral features
        laterals = []
        for i, feat in enumerate(features):
            laterals.append(self.lateral_convs[i](feat))

        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode='bilinear',
                align_corners=False
            )

        # Output convolutions
        outputs = []
        for i, lat in enumerate(laterals):
            outputs.append(self.output_convs[i](lat))

        # Return highest resolution (stride 4)
        return outputs[0]
