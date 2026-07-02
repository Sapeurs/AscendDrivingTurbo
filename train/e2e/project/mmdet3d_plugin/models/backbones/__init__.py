"""Backbone 网络模块。

该模块实现了各种特征提取 Backbone 网络，用于从原始传感器数据中提取特征。

包含的 Backbone:
    - ResNet: 图像 Backbone，用于从相机图像提取特征
    - BEVFormerEncoder: BEV 编码器，用于将图像特征转换为 BEV 特征
    - PVEncoder: PV 编码器，用于透视视图特征编码
    - VoxelNet: 体素网络，用于 LiDAR 点云特征提取
    - HNet: 地平线高效 backbone（Hybrid Efficient Network），专为征程 6 芯片设计
    - EfficientNetV2: Google 高效卷积网络，使用 Fused-MBConv 提升训练速度
"""
from typing import List, Optional, Tuple
import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


class BasicBlock(nn.Module):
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


class Bottleneck(nn.Module):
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
class ResNet(BaseModule):
    """ResNet 图像 Backbone。

    用于从相机图像提取特征的经典卷积神经网络。

    Args:
        depth (int): ResNet 深度，可选 18, 34, 50, 101, 152
        num_stages (int): 阶段数量
        out_indices (tuple): 输出特征图的阶段索引
        frozen_stages (int): 冻结的阶段数
        norm_eval (bool): 是否将 BN 设为 eval 模式
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> backbone = ResNet(depth=50, num_stages=4, out_indices=(0, 1, 2, 3))
        >>> features = backbone(images)
    """

    _depth_config = {
        18: (BasicBlock, [2, 2, 2, 2]),
        34: (BasicBlock, [3, 4, 6, 3]),
        50: (Bottleneck, [3, 4, 6, 3]),
        101: (Bottleneck, [3, 4, 23, 3]),
        152: (Bottleneck, [3, 8, 36, 3]),
    }

    def __init__(
        self,
        depth: int = 50,
        num_stages: int = 4,
        out_indices: tuple = (0, 1, 2, 3),
        frozen_stages: int = -1,
        norm_eval: bool = False,
        style: str = 'pytorch',
        norm_cfg: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.depth = depth
        self.num_stages = num_stages
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.norm_eval = norm_eval

        block, stage_blocks = self._depth_config[depth]
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.stages = nn.ModuleList()
        channels = [64, 128, 256, 512]
        for i in range(num_stages):
            stride = 1 if i == 0 else 2
            num_blocks = stage_blocks[i]
            stage = self._make_stage(block, channels[i], num_blocks, stride)
            self.stages.append(stage)

        self._freeze_stages()

    def _make_stage(self, block, mid_channels, num_blocks, stride):
        downsample = None
        out_channels = mid_channels * block.expansion
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [block(self.in_channels, mid_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, mid_channels))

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
            x (torch.Tensor): 输入图像张量 [B, 3, H, W]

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


@MODELS.register_module()
class BEVFormerEncoder(BaseModule):
    """BEVFormer BEV 编码器。

    用于将多视角图像特征转换为鸟瞰图（BEV）特征的编码器。
    使用 Transformer 和可变形注意力机制实现跨视角特征融合。

    Args:
        num_layers (int): Transformer 层数
        embed_dims (int): 嵌入维度
        bev_h (int): BEV 网格高度
        bev_w (int): BEV 网格宽度
        return_intermediate (bool): 是否返回中间层结果
        feedforward_channels (int): FFN 隐藏层维度
        dropout (float): Dropout 概率
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> encoder = BEVFormerEncoder(num_layers=6, embed_dims=256)
        >>> bev_features = encoder(image_features)
    """

    def __init__(
        self,
        num_layers: int = 6,
        embed_dims: int = 256,
        bev_h: int = 200,
        bev_w: int = 200,
        return_intermediate: bool = False,
        feedforward_channels: int = 1024,
        dropout: float = 0.1,
        transformerlayers: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.num_layers = num_layers
        self.embed_dims = embed_dims
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.return_intermediate = return_intermediate

        self.bev_queries = nn.Parameter(torch.randn(1, bev_h * bev_w, embed_dims) * 0.01)
        self.bev_pos_embed = nn.Parameter(torch.randn(1, bev_h * bev_w, embed_dims) * 0.01)

        self.encoder_layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict({
                'self_attn': nn.MultiheadAttention(embed_dims, 8, dropout=dropout, batch_first=True),
                'cross_attn': nn.MultiheadAttention(embed_dims, 8, dropout=dropout, batch_first=True),
                'ffn': nn.Sequential(
                    nn.Linear(embed_dims, feedforward_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(feedforward_channels, embed_dims),
                ),
                'norm1': nn.LayerNorm(embed_dims),
                'norm2': nn.LayerNorm(embed_dims),
                'norm3': nn.LayerNorm(embed_dims),
                'dropout': nn.Dropout(dropout),
            })
            self.encoder_layers.append(layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W] 或 [B, N, C]

        Returns:
            torch.Tensor: BEV 特征张量 [B, C, H_bev, W_bev]
        """
        B = x.shape[0]

        if x.dim() == 4:
            memory = x.flatten(2).permute(0, 2, 1)
        else:
            memory = x

        bev_queries = self.bev_queries.expand(B, -1, -1)
        bev_pos = self.bev_pos_embed.expand(B, -1, -1)

        intermediates = []
        output = bev_queries

        for layer in self.encoder_layers:
            q = output + bev_pos
            sa_out, _ = layer['self_attn'](q, q, output)
            output = layer['norm1'](output + layer['dropout'](sa_out))

            q = output + bev_pos
            ca_out, _ = layer['cross_attn'](q, memory, memory)
            output = layer['norm2'](output + layer['dropout'](ca_out))

            ffn_out = layer['ffn'](output)
            output = layer['norm3'](output + layer['dropout'](ffn_out))

            if self.return_intermediate:
                intermediates.append(output)

        if self.return_intermediate:
            output = intermediates[-1]

        bev = output.permute(0, 2, 1).view(B, self.embed_dims, self.bev_h, self.bev_w)
        return bev


@MODELS.register_module()
class PVEncoder(BaseModule):
    """PV 编码器（透视视图编码器）。

    用于透视视图特征编码的网络，处理多视角图像特征。

    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        num_layers (int): 网络层数
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> encoder = PVEncoder(in_channels=256, out_channels=256, num_layers=4)
        >>> pv_features = encoder(image_features)
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 256, num_layers: int = 4, init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            self.layers.append(nn.Sequential(
                nn.Conv2d(c_in, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ))
        self.relu = nn.ReLU(inplace=True)
        self.proj = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: PV 特征张量
        """
        x = self.proj(x)
        for layer in self.layers:
            x = self.relu(x + layer(x))
        return x


@MODELS.register_module()
class VoxelNet(BaseModule):
    """VoxelNet LiDAR 特征提取网络。

    用于从 LiDAR 点云数据中提取特征的体素化网络。
    包含体素特征编码（VFE）、伪图像散射和 2D 骨干网络。

    Args:
        in_channels (int): 输入通道数（点云特征维度）
        out_channels (int): 输出通道数
        voxel_size (list): 体素尺寸 [x, y, z]
        point_cloud_range (list): 点云范围 [x_min, y_min, z_min, x_max, y_max, z_max]
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> net = VoxelNet(in_channels=4, out_channels=256)
        >>> lidar_features = net(voxels)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 256,
        voxel_size: Optional[list] = None,
        point_cloud_range: Optional[list] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.voxel_size = voxel_size or [0.1, 0.1, 0.2]
        self.point_cloud_range = point_cloud_range or [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

        self.vfe = nn.Sequential(
            nn.Linear(in_channels, 64, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, out_channels, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

        grid_size = [
            int((self.point_cloud_range[3] - self.point_cloud_range[0]) / self.voxel_size[0]),
            int((self.point_cloud_range[4] - self.point_cloud_range[1]) / self.voxel_size[1]),
        ]

        self.backbone_2d = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入体素张量 [B, in_channels, D, H, W] 或 [N_voxels, max_points, C]

        Returns:
            torch.Tensor: LiDAR 特征张量 [B, C, H', W']
        """
        if x.dim() == 5:
            B, C, D, H, W = x.shape
            x = x.permute(0, 2, 3, 4, 1).reshape(-1, C)
            mask = x.abs().sum(dim=-1) > 0
            if mask.any():
                x_valid = x[mask]
                x_valid = self.vfe(x_valid)
                x[mask] = F.pad(x_valid, (0, 0), value=0) if x_valid.shape[-1] != C else x_valid
            x = x.reshape(B, D, H, W, -1).permute(0, 4, 1, 2, 3)
            x = x.max(dim=2)[0]
            x = self.backbone_2d(x)
            return x

        if x.dim() == 3:
            N, P, C = x.shape
            x_flat = x.reshape(-1, C)
            mask = x_flat.abs().sum(dim=-1) > 0
            x_feat = torch.zeros(N * P, self.out_channels, device=x.device, dtype=x.dtype)
            if mask.any():
                x_feat[mask] = self.vfe(x_flat[mask])
            x_feat = x_feat.reshape(N, P, self.out_channels)
            x_feat = x_feat.max(dim=1)[0]
            return x_feat

        return self.backbone_2d(x)


from .hnet import HNet
from .efficientnetv2 import EfficientNetV2

__all__ = ['ResNet', 'BEVFormerEncoder', 'PVEncoder', 'VoxelNet', 'HNet', 'EfficientNetV2']
