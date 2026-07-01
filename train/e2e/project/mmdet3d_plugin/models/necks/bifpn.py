"""BiFPN (Bidirectional Feature Pyramid Network) 颈部网络模块。

BiFPN 是用于目标检测的高效多尺度特征融合网络，出自论文：
"EfficientDet: Scalable and Efficient Object Detection" (CVPR 2020)
https://arxiv.org/abs/1911.09070

相比标准 FPN 的主要改进：
    1. 双向特征融合：自顶向下 + 自底向上路径，信息流动更充分
    2. 加权特征融合：学习不同输入特征的权重，而非简单相加
    3. 快速归一化融合：使用 ε=0.0001 避免数值不稳定
    4. 移除原始输入节点：减少计算开销

网络结构（以 4 个输入为例）：
    - 自顶向下路径：P7 -> P6 -> P5 -> P4 -> P3
    - 自底向上路径：P3 -> P4 -> P5 -> P6 -> P7
    - 每个节点接收 2-3 个输入，通过加权融合

加权融合公式：
    output = sum(w_i * x_i) / (sum(w_i) + ε)
    其中 w_i 是可学习的权重，通过 ReLU 确保非负

Args:
    in_channels (list[int]): 各尺度输入通道数
    out_channels (int): 输出通道数，默认 256
    num_levels (int): 特征层级数量，默认 5（P3-P7）
    num_bifpn_layers (int): BiFPN 层数（重复次数），默认 3
    init_cfg (Optional[dict]): 初始化配置

Examples:
    >>> neck = BiFPN(in_channels=[64, 128, 192, 384, 512], out_channels=256)
    >>> features = neck([p3, p4, p5, p6, p7])
"""
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.registry import MODELS


class BIFPNNode(nn.Module):
    """BiFPN 融合节点。

    实现加权特征融合：
        output = (w1 * x1 + w2 * x2 + ...) / (w1 + w2 + ... + ε)

    权重 w_i 通过 ReLU 确保非负，实现快速归一化。

    Args:
        num_inputs (int): 输入特征数量，通常 2 或 3
        out_channels (int): 输出通道数
        eps (float): 数值稳定性常数，默认 0.0001
    """

    def __init__(self, num_inputs: int = 2, out_channels: int = 256, eps: float = 0.0001):
        super().__init__()
        self.num_inputs = num_inputs
        self.out_channels = out_channels
        self.eps = eps

        # 可学习的融合权重
        self.weights = nn.Parameter(torch.ones(num_inputs))

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """加权特征融合。

        Args:
            inputs (List[torch.Tensor]): 输入特征列表

        Returns:
            torch.Tensor: 融合后的特征
        """
        # 确保权重非负
        weights = F.relu(self.weights)
        # 加权求和并归一化
        out = sum(w * x for w, x in zip(weights, inputs)) / (weights.sum() + self.eps)
        return out


class BiFPNLayer(nn.Module):
    """单层 BiFPN 网络。

    实现完整的双向特征融合路径：
        1. 自顶向下路径：从最高层开始，逐层上采样并与低层融合
        2. 自底向上路径：从最低层开始，逐层下采样并与高层融合

    Args:
        num_levels (int): 特征层级数量
        in_channels (list[int]): 各层级输入通道数
        out_channels (int): 输出通道数
    """

    def __init__(self, num_levels: int = 5, in_channels: List[int] = None, out_channels: int = 256):
        super().__init__()
        self.num_levels = num_levels
        self.out_channels = out_channels

        if in_channels is None:
            in_channels = [out_channels] * num_levels

        # 自顶向下路径的融合节点
        # 每个节点融合：当前层横向连接 + 上一层上采样
        self.td_nodes = nn.ModuleList()
        for i in range(num_levels):
            self.td_nodes.append(BIFPNNode(num_inputs=2, out_channels=out_channels))

        # 自底向上路径的融合节点
        # 每个节点融合：当前层横向连接 + 下一层下采样
        self.bd_nodes = nn.ModuleList()
        for i in range(num_levels):
            self.bd_nodes.append(BIFPNNode(num_inputs=2, out_channels=out_channels))

        # 横向连接：1x1 卷积统一通道数
        self.lateral_convs = nn.ModuleList()
        for i in range(num_levels):
            self.lateral_convs.append(nn.Conv2d(in_channels[i], out_channels, 1))

        # 下采样卷积：用于自底向上路径
        self.downsample_convs = nn.ModuleList()
        for i in range(num_levels - 1):
            self.downsample_convs.append(
                nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1)
            )

    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """前向传播。

        Args:
            inputs (List[torch.Tensor]): 输入特征列表 [P3, P4, P5, P6, P7]

        Returns:
            List[torch.Tensor]: 融合后的特征列表
        """
        # 横向连接：统一通道数
        feats = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]

        # 自顶向下路径
        td_feats = [None] * self.num_levels
        # 最高层只有横向连接
        td_feats[-1] = feats[-1]
        for i in range(self.num_levels - 2, -1, -1):
            # 上采样上一层的特征
            upsampled = F.interpolate(
                td_feats[i + 1], size=feats[i].shape[2:], mode='bilinear', align_corners=False
            )
            td_feats[i] = self.td_nodes[i]([feats[i], upsampled])

        # 自底向上路径
        bd_feats = [None] * self.num_levels
        # 最低层只有横向连接
        bd_feats[0] = feats[0]
        for i in range(1, self.num_levels):
            # 下采样下一层的特征
            downsampled = self.downsample_convs[i - 1](bd_feats[i - 1])
            bd_feats[i] = self.bd_nodes[i]([feats[i], downsampled])

        return bd_feats


@MODELS.register_module()
class BiFPN(BaseModule):
    """双向特征金字塔网络（Bidirectional Feature Pyramid Network）。

    根据论文 "EfficientDet: Scalable and Efficient Object Detection" (CVPR 2020) 实现。

    核心创新：
        1. 双向特征融合：信息可以从顶层流向底层，也可以从底层流向顶层
        2. 加权特征融合：学习不同输入特征的重要性，而非简单相加
        3. 快速归一化：使用 ReLU 确保权重非负，避免复杂的归一化操作

    Args:
        in_channels (list[int]): 各尺度输入通道数。
            例如来自 EfficientNetV2 的 [48, 64, 128, 160, 256]。
        out_channels (int): 输出通道数，默认 256。
        num_levels (int): 特征层级数量，默认 5（P3-P7）。
        num_bifpn_layers (int): BiFPN 层重复次数，默认 3。
            更多层数可以提升融合效果，但增加计算开销。
        init_cfg (Optional[dict]): 初始化配置。

    Returns:
        List[torch.Tensor]: 多尺度特征图列表 [P3, P4, P5, P6, P7]
            每个特征图通道数统一为 out_channels。

    Examples:
        >>> # 配合 EfficientNetV2 使用
        >>> neck = BiFPN(
        ...     in_channels=[48, 64, 128, 160, 256],  # EfficientNetV2-S 输出
        ...     out_channels=256,
        ...     num_levels=5,
        ...     num_bifpn_layers=3,
        ... )
        >>> features = backbone(images)  # 5 个尺度的特征
        >>> fused = neck(features)  # 融合后的 5 个尺度特征
    """

    def __init__(
        self,
        in_channels: Union[int, List[int]] = 256,
        out_channels: int = 256,
        num_levels: int = 5,
        num_bifpn_layers: int = 3,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)

        if isinstance(in_channels, int):
            in_channels = [in_channels] * num_levels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_levels = num_levels

        # 构建多层 BiFPN
        self.bifpn_layers = nn.ModuleList()
        for i in range(num_bifpn_layers):
            self.bifpn_layers.append(
                BiFPNLayer(
                    num_levels=num_levels,
                    in_channels=in_channels if i == 0 else [out_channels] * num_levels,
                    out_channels=out_channels,
                )
            )

    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        """前向传播。

        Args:
            inputs (List[torch.Tensor]): 输入特征列表，每个元素对应一个尺度的特征图。

        Returns:
            List[torch.Tensor]: 融合后的多尺度特征图列表。
        """
        assert len(inputs) == self.num_levels, \
            f"Expected {self.num_levels} input features, got {len(inputs)}"

        x = inputs
        for bifpn_layer in self.bifpn_layers:
            x = bifpn_layer(x)

        return x
