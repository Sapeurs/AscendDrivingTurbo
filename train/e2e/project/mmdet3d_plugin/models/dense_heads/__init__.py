"""任务头模块。

该模块实现了各种任务头（Head），用于不同的感知和预测任务。
每个任务头继承自 BaseModule，实现 forward、loss、predict 三个方法。

包含的任务头:
    - MotionHead: 运动预测头，预测目标未来轨迹
    - MapHead: 地图分割头，预测地图元素
    - PNCHead: 规控头，预测规划控制轨迹
    - SimulationScoreHead: 仿真评分头，评估预测质量
    - OccHead: 占据网络头，预测3D占据网格
    - Cyc2DHead: 2D检测头，用于透视视图检测
    - LiDARLandHead: LiDAR车道线检测头
"""
from typing import Dict, List, Optional

import torch
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class MotionHead(BaseModule):
    """运动预测头。

    该头用于预测目标（如车辆、行人）的未来运动轨迹。
    支持多模态预测，输出多个可能的未来轨迹。

    Args:
        in_channels (int): 输入特征通道数
        num_fut_ts (int): 未来时间步数
        num_modes (int): 预测模式数量（多模态）
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = MotionHead(in_channels=256, num_fut_ts=12, num_modes=6)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_fut_ts: int = 12, num_modes: int = 6, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_fut_ts = num_fut_ts
        self.num_modes = num_modes
        self.task_loss_weight = task_loss_weight
        self.fc = nn.Linear(in_channels, num_modes * num_fut_ts * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 运动预测结果 [B, num_modes * num_fut_ts * 2]
        """
        return self.fc(x.mean(dim=[2, 3]))

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算运动预测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'mo_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行运动预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'mo_pred': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class MapHead(BaseModule):
    """地图分割头。

    该头用于预测地图元素（如车道线、道路边界等）的分割结果。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 分割类别数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = MapHead(in_channels=256, num_classes=3)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 3, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 地图分割预测 [B, num_classes, H, W]
        """
        return self.conv(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算地图分割损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'map_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行地图分割预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'map_pred': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class PNCHead(BaseModule):
    """规控头（Planning and Control Head）。

    该头用于预测车辆的规划控制轨迹，输出未来的行驶路径。

    Args:
        in_channels (int): 输入特征通道数
        num_fut_ts (int): 未来时间步数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = PNCHead(in_channels=256, num_fut_ts=12)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_fut_ts: int = 12, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_fut_ts = num_fut_ts
        self.task_loss_weight = task_loss_weight
        self.fc = nn.Linear(in_channels, num_fut_ts * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 规控预测结果 [B, num_fut_ts * 2]
        """
        return self.fc(x.mean(dim=[2, 3]))

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算规控损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'pnc_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行规控预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'pnc_pred': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class SimulationScoreHead(BaseModule):
    """仿真评分头。

    该头用于评估预测轨迹的质量，输出仿真评分。

    Args:
        in_channels (int): 输入特征通道数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = SimulationScoreHead(in_channels=256)
        >>> score = head(features)
    """

    def __init__(self, in_channels: int = 256, task_loss_weight: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.task_loss_weight = task_loss_weight
        self.fc = nn.Linear(in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 仿真评分 [B, 1]
        """
        return self.fc(x.mean(dim=[2, 3]))

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算仿真评分损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'sim_score_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行仿真评分预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'sim_score': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class OccHead(BaseModule):
    """占据网络头（Occupancy Head）。

    该头用于预测3D占据网格，表示空间中每个体素是否被占据及类别。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 占据类别数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = OccHead(in_channels=256, num_classes=18)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 18, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.conv = nn.Conv3d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, D, H, W]

        Returns:
            torch.Tensor: 占据预测结果 [B, num_classes, D, H, W]
        """
        return self.conv(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算占据网络损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'occ_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行占据网络预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'occ_pred': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class Cyc2DHead(BaseModule):
    """2D检测头（Cycle 2D Head）。

    该头用于透视视图（PV）下的2D目标检测。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 检测类别数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = Cyc2DHead(in_channels=256, num_classes=10)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 10, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 2D检测预测 [B, num_classes, H, W]
        """
        return self.conv(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算2D检测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'cyc2d_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行2D检测预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'cyc2d_pred': self.forward(x)[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class LiDARLandHead(BaseModule):
    """LiDAR车道线检测头。

    该头用于基于 LiDAR 点云的车道线检测任务。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 车道线类别数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = LiDARLandHead(in_channels=256, num_classes=5)
        >>> pred = head(features)
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 5, task_loss_weight: float = 1.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 车道线检测预测 [B, num_classes, H, W]
        """
        return self.conv(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算车道线检测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        return {'lidar_land_loss': pred.mean() * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行车道线检测预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        return [{'lidar_land_pred': self.forward(x)[i]} for i in range(x.shape[0])]
