"""Neck 网络模块。

该模块实现了特征融合 Neck 网络，用于连接 Backbone 和任务头之间的特征处理。

包含的 Neck:
    - FPN: 特征金字塔网络，用于多尺度特征融合
"""
from typing import Optional
import torch
from mmengine.model import BaseModule
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class FPN(BaseModule):
    """特征金字塔网络（Feature Pyramid Network）。

    FPN 通过自顶向下的路径和横向连接，将不同尺度的特征图进行融合，
    生成具有丰富语义信息的多尺度特征表示。

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        num_outs (int): 输出特征图数量
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> neck = FPN(in_channels=256, out_channels=256, num_outs=5)
        >>> features = neck(backbone_features)
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 256, num_outs: int = 5, init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_outs = num_outs
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(num_outs)
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in range(num_outs)
        ])

    def forward(self, inputs: torch.Tensor):
        """前向传播。

        Args:
            inputs (torch.Tensor): 输入特征张量

        Returns:
            List[torch.Tensor]: 多尺度特征图列表
        """
        laterals = [lateral_conv(inputs) for lateral_conv in self.lateral_convs]
        outs = [fpn_conv(lateral) for fpn_conv, lateral in zip(self.fpn_convs, laterals)]
        return outs
