"""Neck 网络模块。

该模块实现了特征融合 Neck 网络，用于连接 Backbone 和任务头之间的特征处理。

包含的 Neck:
    - FPN: 特征金字塔网络，用于多尺度特征融合
"""
from typing import List, Optional, Union
import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class FPN(BaseModule):
    """特征金字塔网络（Feature Pyramid Network）。

    FPN 通过自顶向下的路径和横向连接，将不同尺度的特征图进行融合，
    生成具有丰富语义信息的多尺度特征表示。

    Args:
        in_channels (list[int]): 各尺度输入通道数
        out_channels (int): 输出通道数
        num_outs (int): 输出特征图数量
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> neck = FPN(in_channels=[256, 512, 1024, 2048], out_channels=256, num_outs=5)
        >>> features = neck(backbone_features)
    """

    def __init__(
        self,
        in_channels: Union[int, List[int]] = 256,
        out_channels: int = 256,
        num_outs: int = 5,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        if isinstance(in_channels, int):
            in_channels = [in_channels] * num_outs

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        for i in range(self.num_ins):
            l_conv = nn.Conv2d(in_channels[i], out_channels, 1)
            fpn_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)

        self.extra_convs = nn.ModuleList()
        for i in range(self.num_outs - self.num_ins):
            self.extra_convs.append(
                nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
            )

    def forward(self, inputs: Union[torch.Tensor, List[torch.Tensor]]) -> List[torch.Tensor]:
        """前向传播。

        Args:
            inputs: 输入特征张量或特征张量列表。
                若为单个张量 [B, C, H, W]，则生成多尺度特征；
                若为列表，每个元素对应一个尺度的特征图。

        Returns:
            List[torch.Tensor]: 多尺度特征图列表
        """
        if isinstance(inputs, torch.Tensor):
            inputs = [inputs]

        if len(inputs) == 1 and self.num_ins > 1:
            base = inputs[0]
            feats = [base]
            for i in range(1, self.num_ins):
                feats.append(F.adaptive_avg_pool2d(feats[-1], None))
            inputs = feats

        assert len(inputs) == self.num_ins, \
            f"Expected {self.num_ins} input features, got {len(inputs)}"

        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        for i in range(self.num_ins - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='bilinear', align_corners=False
            )

        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(self.num_ins)
        ]

        for extra_conv in self.extra_convs:
            outs.append(extra_conv(outs[-1]))

        return outs[:self.num_outs]
