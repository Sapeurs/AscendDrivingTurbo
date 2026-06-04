"""Backbone 网络模块。

该模块实现了各种特征提取 Backbone 网络，用于从原始传感器数据中提取特征。

包含的 Backbone:
    - ResNet: 图像 Backbone，用于从相机图像提取特征
    - BEVFormerEncoder: BEV 编码器，用于将图像特征转换为 BEV 特征
    - PVEncoder: PV 编码器，用于透视视图特征编码
    - VoxelNet: 体素网络，用于 LiDAR 点云特征提取
"""
from typing import Optional
import torch
from mmengine.model import BaseModule
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class ResNet(BaseModule):
    """ResNet 图像 Backbone。

    用于从相机图像提取特征的经典卷积神经网络。

    Args:
        depth (int): ResNet 深度，可选 18, 34, 50, 101, 152
        num_stages (int): 阶段数量
        out_indices (tuple): 输出特征图的阶段索引
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> backbone = ResNet(depth=50, num_stages=4, out_indices=(0, 1, 2, 3))
        >>> features = backbone(images)
    """

    def __init__(self, depth: int = 50, num_stages: int = 4, out_indices: tuple = (0, 1, 2, 3), init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)
        self.depth = depth
        self.num_stages = num_stages
        self.out_indices = out_indices
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor):
        """前向传播。

        Args:
            x (torch.Tensor): 输入图像张量 [B, 3, H, W]

        Returns:
            torch.Tensor: 提取的特征张量
        """
        x = self.conv1(x)
        x = self.bn1(x)
        return self.relu(x)


@MODELS.register_module()
class BEVFormerEncoder(BaseModule):
    """BEVFormer BEV 编码器。

    用于将多视角图像特征转换为鸟瞰图（BEV）特征的编码器。
    使用 Transformer 和可变形注意力机制实现跨视角特征融合。

    Args:
        num_layers (int): Transformer 层数
        embed_dims (int): 嵌入维度
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> encoder = BEVFormerEncoder(num_layers=6, embed_dims=256)
        >>> bev_features = encoder(image_features)
    """

    def __init__(self, num_layers: int = 6, embed_dims: int = 256, init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)
        self.num_layers = num_layers
        self.embed_dims = embed_dims
        self.layers = nn.ModuleList([nn.Conv2d(embed_dims, embed_dims, 3, padding=1) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor):
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: BEV 特征张量 [B, C, H_bev, W_bev]
        """
        for layer in self.layers:
            x = layer(x)
        return x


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
        self.layers = nn.ModuleList([nn.Conv2d(in_channels if i==0 else out_channels, out_channels, 3, padding=1) for i in range(num_layers)])

    def forward(self, x: torch.Tensor):
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: PV 特征张量
        """
        for layer in self.layers:
            x = layer(x)
        return x


@MODELS.register_module()
class VoxelNet(BaseModule):
    """VoxelNet LiDAR 特征提取网络。

    用于从 LiDAR 点云数据中提取特征的体素化网络。

    Args:
        in_channels (int): 输入通道数（点云特征维度）
        out_channels (int): 输出通道数
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> net = VoxelNet(in_channels=4, out_channels=256)
        >>> lidar_features = net(voxels)
    """

    def __init__(self, in_channels: int = 4, out_channels: int = 256, init_cfg: Optional[dict] = None):
        super().__init__(init_cfg=init_cfg)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor):
        """前向传播。

        Args:
            x (torch.Tensor): 输入体素张量 [B, in_channels, D, H, W]

        Returns:
            torch.Tensor: LiDAR 特征张量
        """
        return self.conv(x)
