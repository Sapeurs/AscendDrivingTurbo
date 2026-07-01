"""HNet (Hybrid Efficient Network) Backbone 网络模块。

HNet 是地平线针对征程 6 系列芯片专门设计的高效 backbone，采用纯 CNN 架构。
支持多种基础 block 类型（DWCB、GroupDWCB、AltDWCB）和 Space2Depth 下采样。

网络特点：
    - 纯 CNN 架构，无 Transformer 依赖
    - 四种 Stage，每个 Stage 进行 2 倍下采样
    - 支持多种 block 变体：DWCB、GroupDWCB、AltDWCB
    - 使用 Space2Depth 进行高效下采样
    - 针对地平线征程 6 芯片硬件特性优化

预定义变体：
    - TinyM: 适用于征程 6M 芯片，通道配置 [64, 128, 192, 384]
    - TinyE: 适用于征程 6E 芯片，通道配置 [48, 96, 192, 384]

Examples:
    >>> # 使用预定义 TinyM 变体
    >>> backbone = HNet(variant='TinyM')
    >>> features = backbone(images)  # 返回 4 个尺度的特征列表

    >>> # 使用自定义配置
    >>> custom_cfg = {
    ...     'depth': [4, 3, 8, 6],
    ...     'block_cls': ['DWCB', 'GroupDWCB', 'AltDWCB', 'DWCB'],
    ...     'width': [64, 128, 192, 384],
    ...     'mlp_ratios': [2, 2, 2, 3],
    ...     'act_layer': nn.GELU,
    ...     'use_layer_scale': True,
    ...     'down_cls': ['S2DDown', 'S2DDown', 'S2DDown', None],
    ... }
    >>> backbone = HNet(variant='Custom', custom_config=custom_cfg)
"""
from typing import List, Optional

import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.registry import MODELS


class S2DDown(nn.Module):
    """Space2Depth 下采样模块。

    使用 space to depth 操作进行降采样，不引入额外参数。
    降采样后空间维度变为原来的 1/stride，channel 维度变为原来的 stride^2 倍。
    该操作充分利用地平线征程 6 芯片对 tensor layout 操作的高效支持。

    Args:
        stride (int): 下采样倍数，默认 2。例如 stride=2 时，H,W 减半，C 变为 4 倍。

    Shape:
        - Input: (N, C, H, W)
        - Output: (N, C * stride^2, H // stride, W // stride)

    Examples:
        >>> down = S2DDown(stride=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = down(x)  # y.shape: (1, 256, 64, 64)
    """

    def __init__(self, stride: int = 2):
        super().__init__()
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.size()
        # 将空间维度分割为 stride x stride 的块
        x = x.view(N, C, H // self.stride, self.stride, W // self.stride, self.stride)
        # 将 stride 维度移到 channel 维度
        x = x.permute(0, 3, 5, 1, 2, 4).reshape(N, C * (self.stride ** 2), H // self.stride, W // self.stride)
        return x


class DWCB(nn.Module):
    """DWConvBlock - HNet 基础 block。

    结构借鉴了 Transformer 的 Attention + MLP 架构，但将 latency 控制在轻量级程度：
    - 主分支：depthwise conv (k=3x3) 进行空间信息融合 + 两个 pointwise conv 进行通道信息融合
    - 残差分支：layer_scale 可学习缩放 + elementwise_add

    公式：out = x + layer_scale * PW2(Act(PW1(DWConv(x))))

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        mlp_ratio (float): MLP 通道扩展比例，默认 2.0。中间层通道数 = out_channels * mlp_ratio
        act_layer (nn.Module): 激活函数类，默认 nn.GELU
        use_layer_scale (bool): 是否对残差分支使用可学习的 layer_scale 缩放，默认 True

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H, W)

    Examples:
        >>> block = DWCB(in_channels=64, out_channels=64, mlp_ratio=2.0)
        >>> x = torch.randn(1, 64, 32, 32)
        >>> y = block(x)  # y.shape: (1, 64, 32, 32)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mlp_ratio: float = 2.0,
        act_layer: nn.Module = nn.GELU,
        use_layer_scale: bool = True,
    ):
        super().__init__()
        mid_channels = int(out_channels * mlp_ratio)

        # 主分支：depthwise conv + pointwise conv * 2
        self.dwconv = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.pwconv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.act = act_layer()
        self.pwconv2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

        # 残差分支：可学习的 layer_scale
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(out_channels, 1, 1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        # 主分支前向传播
        out = self.dwconv(x)
        out = self.act(self.pwconv1(out))
        out = self.pwconv2(out)

        # 残差连接
        if self.use_layer_scale:
            out = out * self.layer_scale

        return out + identity


class GroupDWCB(nn.Module):
    """GroupDWCB - 基于 DWCB 的轻量化改进。

    相比 DWCB，将第一个 pointwise conv 改为 pointwise group 卷积以提速。
    实验观察：当满足 ① channel 数量不太小 ② 较浅的层 两个条件时，
    GroupDWCB 可以达到精度无损，同时提升推理速度。

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        mlp_ratio (float): MLP 通道扩展比例，默认 2.0
        groups (int): group 卷积的组数，默认 2
        act_layer (nn.Module): 激活函数类，默认 nn.GELU
        use_layer_scale (bool): 是否使用 layer_scale，默认 True

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H, W)

    Examples:
        >>> block = GroupDWCB(in_channels=128, out_channels=128, groups=2)
        >>> x = torch.randn(1, 128, 16, 16)
        >>> y = block(x)  # y.shape: (1, 128, 16, 16)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mlp_ratio: float = 2.0,
        groups: int = 2,
        act_layer: nn.Module = nn.GELU,
        use_layer_scale: bool = True,
    ):
        super().__init__()
        mid_channels = int(out_channels * mlp_ratio)

        # 主分支：depthwise conv + pointwise group conv + pointwise conv
        self.dwconv = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.pwconv1 = nn.Conv2d(in_channels, mid_channels, 1, groups=groups, bias=False)
        self.act = act_layer()
        self.pwconv2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

        # 残差分支
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(out_channels, 1, 1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.dwconv(x)
        out = self.act(self.pwconv1(out))
        out = self.pwconv2(out)

        if self.use_layer_scale:
            out = out * self.layer_scale

        return out + identity


class AltDWCB(nn.Module):
    """AltDWCB - DWCB 的交替 kernel 变种。

    相比 DWCB，将 depthwise conv 的 kernel 改为 (1,5) 或 (5,1)，
    根据 block 所在层次位置交替使用水平/垂直方向的卷积核。
    实验表明，在层数较多的 stage 使用交替 kernel 可带来性能提升。

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        mlp_ratio (float): MLP 通道扩展比例，默认 2.0
        use_horizontal (bool): 是否使用水平 kernel (1,5)，否则使用垂直 (5,1)
        act_layer (nn.Module): 激活函数类，默认 nn.GELU
        use_layer_scale (bool): 是否使用 layer_scale，默认 True

    Shape:
        - Input: (N, in_channels, H, W)
        - Output: (N, out_channels, H, W)

    Examples:
        >>> # 水平方向卷积
        >>> block_h = AltDWCB(192, 192, use_horizontal=True)
        >>> # 垂直方向卷积
        >>> block_v = AltDWCB(192, 192, use_horizontal=False)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mlp_ratio: float = 2.0,
        use_horizontal: bool = True,
        act_layer: nn.Module = nn.GELU,
        use_layer_scale: bool = True,
    ):
        super().__init__()
        mid_channels = int(out_channels * mlp_ratio)
        # 根据 use_horizontal 选择水平或垂直 kernel
        kernel_size = (1, 5) if use_horizontal else (5, 1)

        self.dwconv = nn.Conv2d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels, bias=False)
        self.pwconv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.act = act_layer()
        self.pwconv2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(out_channels, 1, 1), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.dwconv(x)
        out = self.act(self.pwconv1(out))
        out = self.pwconv2(out)

        if self.use_layer_scale:
            out = out * self.layer_scale

        return out + identity


# Block 类型注册表
BLOCK_REGISTRY = {
    'DWCB': DWCB,
    'GroupDWCB': GroupDWCB,
    'AltDWCB': AltDWCB,
}

# 预定义变体配置
VARIANT_CONFIGS = {
    'TinyM': {
        'depth': [4, 3, 8, 6],                    # 每个 stage 的 block 数量
        'block_cls': ['GroupDWCB', 'GroupDWCB', 'AltDWCB', 'DWCB'],  # 每个 stage 的 block 类型
        'width': [64, 128, 192, 384],             # 每个 stage 的输出通道数
        'mlp_ratios': [2, 2, 2, 3],               # 每个 stage 的 MLP 扩展比例
        'act_layer': nn.GELU,                     # 激活函数
        'use_layer_scale': True,                  # 是否使用 layer_scale
        'down_cls': ['S2DDown', 'S2DDown', 'S2DDown', None],  # 每个 stage 后的下采样方式
    },
    'TinyE': {
        'depth': [3, 3, 8, 6],
        'block_cls': ['DWCB', 'GroupDWCB', 'AltDWCB', 'DWCB'],
        'width': [48, 96, 192, 384],
        'mlp_ratios': [2, 2, 2, 3],
        'act_layer': nn.GELU,
        'use_layer_scale': True,
        'down_cls': ['S2DDown', 'S2DDown', 'S2DDown', None],
    },
}


@MODELS.register_module()
class HNet(BaseModule):
    """HNet (Hybrid Efficient Network) 特征提取骨干网络。

    专为地平线征程 6 系列芯片设计的高效 backbone，采用纯 CNN 架构。
    总体分为四个 stage，每个 stage 会进行一次 2 倍下采样。

    网络结构：
        - Stem: 初始下采样卷积层 (stride=2)
        - Stage 1-3: 特征提取 + S2DDown 下采样
        - Stage 4: 最终特征提取（无下采样）

    使用建议：
        1. 多 camera 场景：front/rear camera 使用较强结构，side camera 使用轻量结构
        2. 快速构建 baseline：先全局使用 DWCB，再尝试 GroupDWCB、AltDWCB 提升速度精度
        3. Stage 2 适合使用 GroupDWCB（channel 不太小且较浅的层）
        4. 层数较多的 stage 适合交替使用 AltDWCB
        5. 初始降采样谨慎使用 S2DDown，优先尝试带 overlap 的降采样方法

    Args:
        variant (str): 预定义变体名称，'TinyM' 或 'TinyE'，默认 'TinyM'
        in_channels (int): 输入通道数，默认 3（RGB 图像）
        out_indices (tuple): 输出特征图的阶段索引，默认 (0, 1, 2, 3) 表示输出所有 stage 的特征
        frozen_stages (int): 冻结的阶段数，-1 表示不冻结，0 表示冻结 stem，1-4 表示冻结对应 stage
        custom_config (Optional[dict]): 自定义配置，覆盖 variant 配置。
            需包含：depth, block_cls, width, mlp_ratios, act_layer, use_layer_scale, down_cls
        init_cfg (Optional[dict]): 初始化配置

    Returns:
        List[torch.Tensor]: 多尺度特征图列表，长度为 len(out_indices)

    Examples:
        >>> # 使用预定义 TinyM 变体
        >>> backbone = HNet(variant='TinyM')
        >>> x = torch.randn(1, 3, 256, 256)
        >>> features = backbone(x)  # 返回 4 个尺度的特征
        >>> # features[0].shape: (1, 64, 128, 128)
        >>> # features[1].shape: (1, 128, 64, 64)
        >>> # features[2].shape: (1, 192, 32, 32)
        >>> # features[3].shape: (1, 384, 16, 16)

        >>> # 只输出 stage 2 和 stage 3 的特征
        >>> backbone = HNet(variant='TinyM', out_indices=(2, 3))
        >>> features = backbone(x)  # 返回 2 个尺度的特征
    """

    def __init__(
        self,
        variant: str = 'TinyM',
        in_channels: int = 3,
        out_indices: tuple = (0, 1, 2, 3),
        frozen_stages: int = -1,
        custom_config: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)

        # 获取配置：优先使用 custom_config，否则使用预定义 variant
        config = custom_config if custom_config else VARIANT_CONFIGS.get(variant)
        if config is None:
            raise ValueError(f"Unknown variant '{variant}', must be one of {list(VARIANT_CONFIGS.keys())} or provide custom_config")

        self.in_channels = in_channels
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.num_stages = len(config['depth'])
        self.config = config

        # Stem: 初始下采样层
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, config['width'][0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(config['width'][0]),
            nn.GELU(),
        )

        # 构建各个 stage
        self.stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(self.num_stages):
            depth = config['depth'][i]
            block_cls = BLOCK_REGISTRY[config['block_cls'][i]]
            width = config['width'][i]
            mlp_ratio = config['mlp_ratios'][i]
            use_layer_scale = config['use_layer_scale']

            # 构建 stage 内的 blocks
            stage = nn.ModuleList()
            for j in range(depth):
                # AltDWCB 需要交替使用水平/垂直 kernel
                use_horizontal = (j % 2 == 0) if config['block_cls'][i] == 'AltDWCB' else True
                block = block_cls(
                    in_channels=width,
                    out_channels=width,
                    mlp_ratio=mlp_ratio,
                    use_horizontal=use_horizontal,
                    act_layer=config['act_layer'],
                    use_layer_scale=use_layer_scale,
                )
                stage.append(block)
            self.stages.append(stage)

            # 构建 stage 后的下采样层
            if config['down_cls'][i] is not None:
                self.downsamples.append(S2DDown(stride=2))
            else:
                self.downsamples.append(None)

        self._freeze_stages()

    def _freeze_stages(self):
        """冻结指定阶段的参数。

        frozen_stages 含义：
            -1: 不冻结任何层
             0: 冻结 stem
             1-4: 冻结 stem + 对应 stage
        """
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
            List[torch.Tensor]: 多尺度特征图列表，每个元素对应 out_indices 中指定的 stage 输出
        """
        # Stem 阶段
        x = self.stem(x)

        # 各个 stage 前向传播
        outs = []
        for i, stage in enumerate(self.stages):
            for block in stage:
                x = block(x)
            if i in self.out_indices:
                outs.append(x)
            if self.downsamples[i] is not None:
                x = self.downsamples[i](x)

        return outs

    def train(self, mode: bool = True):
        """设置训练/评估模式。

        Args:
            mode (bool): True 为训练模式，False 为评估模式
        """
        super().train(mode)
        self._freeze_stages()
