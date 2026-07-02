"""EfficientNetV2 Backbone 网络模块。

EfficientNetV2 是 Google 于 2021 年提出的高效卷积网络，出自论文：
"EfficientNetV2: Smaller Models and Faster Training" (ICML 2021)
https://arxiv.org/abs/2104.00298

相比 EfficientNetV1 的主要改进：
    1. 引入 Fused-MBConv 模块：在网络浅层使用普通 3x3 卷积替代 depthwise conv，提升训练速度
    2. 使用更小的 expansion ratio（4 而非 6），减少内存访问开销
    3. 偏好更小的 kernel size（3x3 而非 5x5），通过堆叠更多层增加感受野
    4. 移除了最后一个 stride=1 的 stage，减少参数和内存开销
    5. 采用非均匀缩放策略，而非同等放大每个 stage

网络模块：
    - MBConv: 与 V1 相同，包含 depthwise conv + SE + pointwise conv
    - Fused-MBConv: 将 expansion conv 和 depthwise conv 融合为普通 3x3 卷积

预定义变体：
    - b0: 基础版，7M 参数
    - s: 小型版，22M 参数
    - m: 中型版，54M 参数
    - l: 大型版，120M 参数

Examples:
    >>> backbone = EfficientNetV2(variant='s', out_indices=(2, 3, 4, 5))
    >>> features = backbone(images)  # 返回多尺度特征列表
"""
from typing import List, Optional

import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.registry import MODELS


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """Stochastic Depth - 随机丢弃整个分支。

    参考: "Deep Networks with Stochastic Depth" (ECCV 2016)

    Args:
        x (torch.Tensor): 输入张量
        drop_prob (float): 丢弃概率
        training (bool): 是否处于训练模式

    Returns:
        torch.Tensor: 输出张量
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """DropPath 包装器，用于随机丢弃整个分支。

    Args:
        drop_prob (float): 丢弃概率
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 注意力模块。

    通过全局平均池化压缩空间信息，然后通过两个全连接层学习通道权重。

    Args:
        in_channels (int): 输入通道数
        se_ratio (float): SE 模块的缩减比例，通常 0.25
    """

    def __init__(self, in_channels: int, se_ratio: float = 0.25):
        super().__init__()
        reduced_channels = max(1, int(in_channels * se_ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, 1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.fc2(self.act(self.fc1(y)))
        return x * self.sigmoid(y)


class MBConv(nn.Module):
    """MBConv 模块（Mobile Inverted Bottleneck Conv）。

    结构：
        1. Expansion conv (1x1) + BN + SiLU
        2. Depthwise conv (3x3) + BN + SiLU
        3. SE 模块（可选）
        4. Projection conv (1x1) + BN
        5. Shortcut 连接（当 stride=1 且输入输出通道相同时）

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        stride (int): 步距
        expand_ratio (float): 扩展比例
        se_ratio (Optional[float]): SE 模块缩减比例，None 表示不使用 SE
        drop_path_rate (float): Stochastic Depth 丢弃概率
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: float = 4.0,
        se_ratio: Optional[float] = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels

        mid_channels = int(in_channels * expand_ratio)

        layers = []
        # Expansion conv (1x1)
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.SiLU(inplace=True),
            ])
        else:
            mid_channels = in_channels

        # Depthwise conv (3x3)
        layers.extend([
            nn.Conv2d(mid_channels, mid_channels, 3, stride=stride, padding=1, groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
        ])

        # SE 模块
        if se_ratio is not None:
            layers.append(SEBlock(mid_channels, se_ratio))

        # Projection conv (1x1)
        layers.extend([
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.conv = nn.Sequential(*layers)

        # Stochastic Depth
        if self.use_residual and drop_path_rate > 0:
            self.drop_path = DropPath(drop_path_rate)
        else:
            self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_residual:
            out = self.drop_path(out) + x
        return out


class FusedMBConv(nn.Module):
    """Fused-MBConv 模块。

    相比 MBConv，将 expansion conv 和 depthwise conv 融合为普通 3x3 卷积。
    主要在网络浅层使用，能更好地利用加速器提升训练速度。

    结构：
        1. Fused conv (3x3) + BN + SiLU
        2. Projection conv (1x1) + BN
        3. Shortcut 连接（当 stride=1 且输入输出通道相同时）

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        stride (int): 步距
        expand_ratio (float): 扩展比例
        se_ratio (Optional[float]): SE 模块缩减比例，None 表示不使用 SE
        drop_path_rate (float): Stochastic Depth 丢弃概率
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: float = 4.0,
        se_ratio: Optional[float] = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        self.stride = stride
        self.use_residual = stride == 1 and in_channels == out_channels

        mid_channels = int(in_channels * expand_ratio)

        layers = []
        # Fused conv (3x3) - 替代 expansion + depthwise
        layers.extend([
            nn.Conv2d(in_channels, mid_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
        ])

        # SE 模块
        if se_ratio is not None:
            layers.append(SEBlock(mid_channels, se_ratio))

        # Projection conv (1x1)
        layers.extend([
            nn.Conv2d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.conv = nn.Sequential(*layers)

        # Stochastic Depth
        if self.use_residual and drop_path_rate > 0:
            self.drop_path = DropPath(drop_path_rate)
        else:
            self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_residual:
            out = self.drop_path(out) + x
        return out


# 预定义变体配置
# 格式: (repeat, kernel_size, stride, expand_ratio, in_channels, out_channels, se_ratio, conv_type)
# conv_type: 0 = MBConv, 1 = Fused-MBConv
VARIANT_CONFIGS = {
    'b0': [
        # (r, k, s, e, i, o, se, type)
        (2, 3, 1, 1, 32, 16, None, 1),      # Stage 1: Fused-MBConv
        (4, 3, 2, 4, 16, 32, None, 1),       # Stage 2: Fused-MBConv
        (4, 3, 2, 4, 32, 48, None, 1),       # Stage 3: Fused-MBConv
        (6, 3, 2, 4, 48, 96, 0.25, 0),       # Stage 4: MBConv + SE
        (9, 3, 1, 6, 96, 112, 0.25, 0),      # Stage 5: MBConv + SE
        (15, 3, 2, 6, 112, 192, 0.25, 0),    # Stage 6: MBConv + SE
    ],
    's': [
        (2, 3, 1, 1, 24, 24, None, 1),
        (4, 3, 2, 4, 24, 48, None, 1),
        (4, 3, 2, 4, 48, 64, None, 1),
        (6, 3, 2, 4, 64, 128, 0.25, 0),
        (9, 3, 1, 6, 128, 160, 0.25, 0),
        (15, 3, 2, 6, 160, 256, 0.25, 0),
    ],
    'm': [
        (3, 3, 1, 1, 24, 24, None, 1),
        (5, 3, 2, 4, 24, 48, None, 1),
        (5, 3, 2, 4, 48, 80, None, 1),
        (7, 3, 2, 4, 80, 160, 0.25, 0),
        (14, 3, 1, 6, 160, 176, 0.25, 0),
        (18, 3, 2, 6, 176, 304, 0.25, 0),
        (5, 3, 1, 6, 304, 512, 0.25, 0),
    ],
    'l': [
        (4, 3, 1, 1, 32, 32, None, 1),
        (7, 3, 2, 4, 32, 64, None, 1),
        (7, 3, 2, 4, 64, 96, None, 1),
        (10, 3, 2, 4, 96, 192, 0.25, 0),
        (19, 3, 1, 6, 192, 224, 0.25, 0),
        (25, 3, 2, 6, 224, 384, 0.25, 0),
        (7, 3, 1, 6, 384, 640, 0.25, 0),
    ],
}


@MODELS.register_module()
class EfficientNetV2(BaseModule):
    """EfficientNetV2 特征提取骨干网络。

    专为高效训练和推理设计的卷积网络，通过以下优化提升性能：
        1. Fused-MBConv 模块加速浅层计算
        2. 更小的 expansion ratio 减少内存访问
        3. 3x3 kernel 堆叠增加感受野
        4. Stochastic Depth 正则化

    Args:
        variant (str): 预定义变体名称，'b0', 's', 'm', 'l'，默认 's'
        in_channels (int): 输入通道数，默认 3（RGB 图像）
        out_indices (tuple): 输出特征图的阶段索引，默认 (2, 3, 4, 5) 对应 4 个尺度
        frozen_stages (int): 冻结的阶段数，-1 表示不冻结
        drop_path_rate (float): Stochastic Depth 丢弃概率，默认 0.1
        init_cfg (Optional[dict]): 初始化配置

    Returns:
        List[torch.Tensor]: 多尺度特征图列表

    Examples:
        >>> backbone = EfficientNetV2(variant='s')
        >>> x = torch.randn(1, 3, 256, 256)
        >>> features = backbone(x)  # 返回 4 个尺度的特征
    """

    def __init__(
        self,
        variant: str = 's',
        in_channels: int = 3,
        out_indices: tuple = (2, 3, 4, 5),
        frozen_stages: int = -1,
        drop_path_rate: float = 0.1,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)

        config = VARIANT_CONFIGS.get(variant)
        if config is None:
            raise ValueError(f"Unknown variant '{variant}', must be one of {list(VARIANT_CONFIGS.keys())}")

        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.num_stages = len(config)

        # Stem: 初始 3x3 卷积
        stem_out_channels = config[0][4]  # 第一个 stage 的输入通道
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_out_channels),
            nn.SiLU(inplace=True),
        )

        # 构建各个 stage
        self.stages = nn.ModuleList()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(c[0] for c in config))]  # Stochastic Depth 线性衰减

        stage_idx = 0
        dpr_idx = 0
        for stage_cfg in config:
            repeat, k, s, e, i, o, se, conv_type = stage_cfg
            stage = nn.ModuleList()
            for j in range(repeat):
                stride = s if j == 0 else 1
                in_ch = i if j == 0 else o
                drop = dpr[dpr_idx]
                dpr_idx += 1

                if conv_type == 1:
                    block = FusedMBConv(in_ch, o, stride, e, se, drop)
                else:
                    block = MBConv(in_ch, o, stride, e, se, drop)
                stage.append(block)
            self.stages.append(stage)
            stage_idx += 1

        # 顶层卷积
        last_out_channels = config[-1][5]
        self.top_conv = nn.Sequential(
            nn.Conv2d(last_out_channels, last_out_channels * 2, 1, bias=False),
            nn.BatchNorm2d(last_out_channels * 2),
            nn.SiLU(inplace=True),
        )

        self._freeze_stages()

    def _freeze_stages(self):
        """冻结指定阶段的参数。"""
        if self.frozen_stages >= 0:
            self.stem.eval()
            for param in self.stem.parameters():
                param.requires_grad = False

        for i in range(self.frozen_stages):
            for block in self.stages[i]:
                block.eval()
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """前向传播。

        Args:
            x (torch.Tensor): 输入图像张量 [B, C, H, W]

        Returns:
            List[torch.Tensor]: 多尺度特征图列表
        """
        x = self.stem(x)

        outs = []
        for i, stage in enumerate(self.stages):
            for block in stage:
                x = block(x)
            if i in self.out_indices:
                outs.append(x)

        x = self.top_conv(x)
        if self.num_stages in self.out_indices:
            outs.append(x)

        return outs

    def train(self, mode: bool = True):
        """设置训练/评估模式。"""
        super().train(mode)
        self._freeze_stages()
