"""FPN (Feature Pyramid Network) 网络模块。

FPN 是用于目标检测的多尺度特征提取网络，出自论文：
"Feature Pyramid Networks for Object Detection" (CVPR 2017)
https://arxiv.org/abs/1612.03144

网络结构：
    - 自底向上路径（Bottom-up）：骨干网络的自然前向传播，生成 C2, C3, C4, C5 等特征层级
    - 自顶向下路径（Top-down）：从最高层开始，通过上采样构建高分辨率的语义特征
    - 横向连接（Lateral connections）：1x1 卷积将底层特征与顶层特征对齐后逐元素相加
    - 输出卷积：每个融合后的特征图经过 3x3 卷积消除上采样的混叠效应，生成 P2, P3, P4, P5
    - P6/P7 等更深层：通过 P5 的 stride-2 卷积生成（非 max pooling）

特点：
    - 以极小的额外计算开销构建多尺度特征金字塔
    - 所有尺度的特征图具有相同的通道数（256 维）
    - 在 Faster R-CNN 等检测器上取得显著提升

Examples:
    >>> # 标准 FPN，输入 ResNet 的 4 个 stage 输出
    >>> neck = FPN(in_channels=[256, 512, 1024, 2048], out_channels=256, num_outs=5)
    >>> # c2, c3, c4, c5 来自 ResNet 的 stage 1-4
    >>> features = neck([c2, c3, c4, c5])
    >>> # 返回 [p2, p3, p4, p5, p6]，每个张量通道数都是 256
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

    根据论文 "Feature Pyramid Networks for Object Detection" (CVPR 2017) 实现。

    网络架构说明：
        1. 自底向上路径：骨干网络（如 ResNet）的自然前向传播
           - C2, C3, C4, C5 分别对应 stage 1, 2, 3, 4 的输出
           - 每个 stage 的空间分辨率比前一个减半

        2. 自顶向下路径：从最高层 C5 开始上采样
           - P5 = lateral_conv(C5)  # 最顶层只有横向连接
           - P4 = lateral_conv(C4) + upsample(P5)
           - P3 = lateral_conv(C3) + upsample(P4)
           - P2 = lateral_conv(C2) + upsample(P3)

        3. 横向连接：1x1 卷积统一通道数
           - 将 C2, C3, C4, C5 的通道数统一为 out_channels（通常 256）

        4. 输出卷积：3x3 卷积消除上采样混叠
           - 每个融合后的特征图经过 3x3 卷积生成最终的 P2, P3, P4, P5

        5. 额外层（P6, P7）：
           - P6 = conv_stride2(P5)  # 3x3 卷积，stride=2
           - P7 = conv_stride2(P6)  # 可选，用于更大尺度的目标

    Args:
        in_channels (list[int]): 各尺度输入通道数，对应骨干网络各 stage 的输出通道。
            例如 ResNet-50 的 [256, 512, 1024, 2048] 分别对应 C2, C3, C4, C5。
            若传入单个整数，则自动复制为 num_outs 个相同值。
        out_channels (int): 输出通道数，默认 256。所有输出特征图（P2-P6）的统一通道数。
        num_outs (int): 输出特征图数量，默认 5。例如 5 表示输出 [P2, P3, P4, P5, P6]。
            若大于输入 stage 数量，则通过 stride-2 卷积生成额外的 P6, P7 等。
        start_level (int): 起始 level 索引，默认 0。
            例如 start_level=1 表示从 C3 开始使用（跳过 C2）。
        end_level (int): 结束 level 索引，默认 -1（表示使用到最后）。
            例如 end_level=-1 表示使用到最后一个输入 stage。
        add_extra_convs (bool): 是否添加额外的卷积层生成 P6/P7，默认 True。
            论文中使用 P5 的 stride-2 卷积生成 P6。
        relu_before_extra_convs (bool): 在额外卷积前是否添加 ReLU，默认 False。
        init_cfg (Optional[dict]): 初始化配置。

    Returns:
        List[torch.Tensor]: 多尺度特征图列表 [P2, P3, P4, P5, P6, ...]
            每个张量的形状为 [B, out_channels, H_i, W_i]，通道数统一为 out_channels。

    Examples:
        >>> # 标准配置：ResNet-50 + FPN
        >>> neck = FPN(
        ...     in_channels=[256, 512, 1024, 2048],  # C2, C3, C4, C5
        ...     out_channels=256,
        ...     num_outs=5,  # 输出 P2, P3, P4, P5, P6
        ... )
        >>> c2 = torch.randn(1, 256, 128, 128)
        >>> c3 = torch.randn(1, 512, 64, 64)
        >>> c4 = torch.randn(1, 1024, 32, 32)
        >>> c5 = torch.randn(1, 2048, 16, 16)
        >>> features = neck([c2, c3, c4, c5])
        >>> # features[0] (P2): (1, 256, 128, 128)
        >>> # features[1] (P3): (1, 256, 64, 64)
        >>> # features[2] (P4): (1, 256, 32, 32)
        >>> # features[3] (P5): (1, 256, 16, 16)
        >>> # features[4] (P6): (1, 256, 8, 8)

        >>> # 配合 HNet 使用
        >>> neck = FPN(
        ...     in_channels=[64, 128, 192, 384],  # HNet TinyM 各 stage 输出
        ...     out_channels=256,
        ...     num_outs=5,
        ... )
    """

    def __init__(
        self,
        in_channels: Union[int, List[int]] = 256,
        out_channels: int = 256,
        num_outs: int = 5,
        start_level: int = 0,
        end_level: int = -1,
        add_extra_convs: bool = True,
        relu_before_extra_convs: bool = False,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)

        if isinstance(in_channels, int):
            in_channels = [in_channels] * num_outs

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.start_level = start_level
        self.end_level = end_level if end_level >= 0 else self.num_ins
        self.add_extra_convs = add_extra_convs
        self.relu_before_extra_convs = relu_before_extra_convs

        # 横向连接：1x1 卷积，将各 stage 特征统一到 out_channels
        # 对应论文中的 "lateral connections"
        self.lateral_convs = nn.ModuleList()
        for i in range(self.start_level, self.end_level):
            self.lateral_convs.append(
                nn.Conv2d(in_channels[i], out_channels, kernel_size=1)
            )

        # FPN 输出卷积：3x3 卷积，消除上采样带来的混叠效应
        # 对应论文中的 "a 3x3 convolution on each merged feature map"
        self.fpn_convs = nn.ModuleList()
        for i in range(self.start_level, self.end_level):
            self.fpn_convs.append(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            )

        # 额外卷积层：用于生成 P6, P7 等更深层
        # 对应论文中的 "P6 is generated by a 3x3 stride-2 conv on P5"
        self.extra_convs = nn.ModuleList()
        extra_levels = num_outs - (self.end_level - self.start_level)
        if self.add_extra_convs and extra_levels > 0:
            for i in range(extra_levels):
                self.extra_convs.append(
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
                )

    def forward(self, inputs: Union[torch.Tensor, List[torch.Tensor]]) -> List[torch.Tensor]:
        """前向传播。

        实现 FPN 的自顶向下路径和横向连接融合。

        Args:
            inputs: 输入特征张量或特征张量列表。
                - 若为列表，每个元素对应骨干网络一个 stage 的输出 [C2, C3, C4, C5, ...]
                - 若为单个张量，则通过自适应池化生成多尺度特征（用于简化配置）

        Returns:
            List[torch.Tensor]: 多尺度特征图列表 [P2, P3, P4, P5, P6, ...]
                每个特征图通道数统一为 out_channels，空间分辨率逐级减半。

        前向传播流程：
            1. 横向连接：对各 stage 特征应用 1x1 卷积统一通道数
            2. 自顶向下融合：从最高层开始，逐层上采样并与低层特征相加
            3. 输出卷积：对每个融合后的特征图应用 3x3 卷积
            4. 额外层：通过 stride-2 卷积生成 P6, P7 等更深层
        """
        # 输入预处理：单个张量转为多尺度列表
        if isinstance(inputs, torch.Tensor):
            inputs = [inputs]

        if len(inputs) == 1 and self.num_ins > 1:
            base = inputs[0]
            feats = [base]
            for i in range(1, self.num_ins):
                feats.append(F.adaptive_avg_pool2d(feats[-1], (feats[-1].shape[-2] // 2, feats[-1].shape[-1] // 2)))
            inputs = feats

        assert len(inputs) == self.num_ins, \
            f"Expected {self.num_ins} input features, got {len(inputs)}"

        # 步骤 1: 横向连接 - 1x1 卷积统一通道数
        # 对应论文 Figure 2(b) 中的 "1x1 conv" lateral connections
        laterals = [
            lateral_conv(inputs[i + self.start_level])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # 步骤 2: 自顶向下融合 - 从最高层开始逐层上采样
        # 对应论文 Figure 2(b) 中的 "upsample" 和 "element-wise add"
        # 例如：P4 = lateral(C4) + upsample(P5)
        for i in range(len(laterals) - 1, 0, -1):
            prev_shape = laterals[i - 1].shape[2:]
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=prev_shape, mode='bilinear', align_corners=False
            )

        # 步骤 3: 输出卷积 - 3x3 卷积消除混叠效应
        # 对应论文中的 "each feature map is appended with a 3x3 convolution"
        outs = [
            self.fpn_convs[i](laterals[i]) for i in range(len(laterals))
        ]

        # 步骤 4: 额外层 - 生成 P6, P7 等
        # 对应论文中的 "P6 is generated by a 3x3 stride-2 conv on P5"
        if self.add_extra_convs:
            extra_source = outs[-1]
            for extra_conv in self.extra_convs:
                if self.relu_before_extra_convs:
                    extra_source = F.relu(extra_source)
                outs.append(extra_conv(extra_source))
                extra_source = outs[-1]

        return outs[:self.num_outs]
