"""HNet Backbone 网络模块。

HNet 是一种高效的特征提取骨干网络，专为自动驾驶场景设计。
支持多尺度特征提取和跨模态特征融合。

Examples:
    >>> backbone = HNet(in_channels=3, out_channels=256, num_stages=4)
    >>> features = backbone(images)
"""
from typing import List, Optional

import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.registry import MODELS


class HNetBasicBlock(nn.Module):
    """HNet 基础残差块。"""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class HNetBottleneck(nn.Module):
    """HNet 瓶颈残差块。"""

    expansion = 4

    def __init__(self, in_channels, mid_channels, stride=1, downsample=None):
        super().__init__()
        out_channels = mid_channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


@MODELS.register_module()
class HNet(BaseModule):
    """HNet 特征提取骨干网络。

    专为自动驾驶场景设计的高效特征提取器，支持多尺度特征输出。

    Args:
        in_channels (int): 输入通道数，默认 3（RGB图像）
        out_channels (int): 基础输出通道数，默认 64
        num_stages (int): 阶段数量，默认 4
        out_indices (tuple): 输出特征图的阶段索引
        frozen_stages (int): 冻结的阶段数，-1表示不冻结
        norm_eval (bool): 是否将BN设为eval模式
        use_bottleneck (bool): 是否使用瓶颈结构
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> backbone = HNet(in_channels=3, out_channels=64, num_stages=4)
        >>> features = backbone(images)  # 返回多尺度特征列表
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 64,
        num_stages: int = 4,
        out_indices: tuple = (0, 1, 2, 3),
        frozen_stages: int = -1,
        norm_eval: bool = False,
        use_bottleneck: bool = True,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.base_channels = out_channels
        self.num_stages = num_stages
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval
        self.use_bottleneck = use_bottleneck

        block = HNetBottleneck if use_bottleneck else HNetBasicBlock
        stage_blocks = [3, 4, 6, 3] if use_bottleneck else [2, 2, 2, 2]

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stages = nn.ModuleList()
        channels = [out_channels, out_channels * 2, out_channels * 4, out_channels * 8]
        for i in range(num_stages):
            stride = 1 if i == 0 else 2
            num_blocks = stage_blocks[i]
            stage = self._make_stage(block, channels[i], num_blocks, stride)
            self.stages.append(stage)

        self._freeze_stages()

    def _make_stage(self, block, mid_channels, num_blocks, stride):
        downsample = None
        out_channels = mid_channels * block.expansion
        if stride != 1 or self.base_channels * (2 ** (len(self.stages))) != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.base_channels if len(self.stages) == 0 else mid_channels * block.expansion // 2,
                         out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [block(self.base_channels if len(self.stages) == 0 else mid_channels * block.expansion // 2,
                       mid_channels, stride, downsample)]
        for _ in range(1, num_blocks):
            layers.append(block(mid_channels * block.expansion, mid_channels))

        return nn.Sequential(*layers)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.conv1.eval()
            self.bn1.eval()
            for param in self.conv1.parameters():
                param.requires_grad = False
            for param in self.bn1.parameters():
                param.requires_grad = False

        for i in range(self.frozen_stages):
            stage = self.stages[i]
            stage.eval()
            for param in stage.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """前向传播。

        Args:
            x (torch.Tensor): 输入图像张量 [B, C, H, W]

        Returns:
            List[torch.Tensor]: 多尺度特征图列表
        """
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        outs = []
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.out_indices:
                outs.append(x)

        return outs

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    m.eval()
