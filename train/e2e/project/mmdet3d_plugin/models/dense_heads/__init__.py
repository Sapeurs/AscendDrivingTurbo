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
import torch.nn.functional as F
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
        hidden_channels (int): 隐藏层通道数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = MotionHead(in_channels=256, num_fut_ts=12, num_modes=6)
        >>> pred = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_fut_ts: int = 12,
        num_modes: int = 6,
        hidden_channels: int = 256,
        task_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_fut_ts = num_fut_ts
        self.num_modes = num_modes
        self.task_loss_weight = task_loss_weight

        self.traj_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, num_modes * num_fut_ts * 2),
        )
        self.mode_cls = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, num_modes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            Dict[str, torch.Tensor]: 包含轨迹和模式分数的字典
        """
        feat = x.mean(dim=[2, 3]) if x.dim() == 4 else x
        B = feat.shape[0]
        traj = self.traj_mlp(feat).view(B, self.num_modes, self.num_fut_ts, 2)
        mode_scores = self.mode_cls(feat)
        return {'traj': traj, 'mode_scores': mode_scores}

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算运动预测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B = x.shape[0]
        device = x.device

        gt_traj = torch.zeros(B, self.num_fut_ts, 2, device=device)
        gt_mode = torch.zeros(B, dtype=torch.long, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_motion'):
                    gt_traj[i] = sample.gt_motion.get('traj', gt_traj[i])
                    gt_mode[i] = sample.gt_motion.get('mode', gt_mode[i])

        traj_loss = F.smooth_l1_loss(pred['traj'][torch.arange(B), gt_mode], gt_traj)
        mode_loss = F.cross_entropy(pred['mode_scores'], gt_mode)
        total_loss = traj_loss + 0.5 * mode_loss

        return {'mo_loss': total_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行运动预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        B = x.shape[0]
        results = []
        for i in range(B):
            best_mode = pred['mode_scores'][i].argmax()
            results.append({
                'mo_pred': pred['traj'][i, best_mode],
                'mode_scores': pred['mode_scores'][i],
            })
        return results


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

        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 地图分割预测 [B, num_classes, H, W]
        """
        return self.seg_head(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算地图分割损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B, _, H, W = pred.shape
        device = x.device

        gt_seg = torch.zeros(B, H, W, dtype=torch.long, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_map'):
                    gt = sample.gt_map
                    if gt.shape[-2:] != (H, W):
                        gt = F.interpolate(gt.unsqueeze(1).float(), size=(H, W), mode='nearest').squeeze(1).long()
                    gt_seg[i] = gt

        seg_loss = F.cross_entropy(pred, gt_seg, ignore_index=255)
        return {'map_loss': seg_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行地图分割预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'map_pred': pred[i].argmax(dim=0)} for i in range(x.shape[0])]


@MODELS.register_module()
class PNCHead(BaseModule):
    """规控头（Planning and Control Head）。

    该头用于预测车辆的规划控制轨迹，输出未来的行驶路径。

    Args:
        in_channels (int): 输入特征通道数
        num_fut_ts (int): 未来时间步数
        hidden_channels (int): 隐藏层通道数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = PNCHead(in_channels=256, num_fut_ts=12)
        >>> pred = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_fut_ts: int = 12,
        hidden_channels: int = 256,
        task_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_fut_ts = num_fut_ts
        self.task_loss_weight = task_loss_weight

        self.plan_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, num_fut_ts * 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 规控预测结果 [B, num_fut_ts, 3] (x, y, yaw)
        """
        feat = x.mean(dim=[2, 3]) if x.dim() == 4 else x
        B = feat.shape[0]
        return self.plan_mlp(feat).view(B, self.num_fut_ts, 3)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算规控损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B = x.shape[0]
        device = x.device

        gt_plan = torch.zeros(B, self.num_fut_ts, 3, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_plan'):
                    gt_plan[i] = sample.gt_plan

        plan_loss = F.smooth_l1_loss(pred, gt_plan)
        return {'pnc_loss': plan_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行规控预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'pnc_pred': pred[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class SimulationScoreHead(BaseModule):
    """仿真评分头。

    该头用于评估预测轨迹的质量，输出仿真评分。

    Args:
        in_channels (int): 输入特征通道数
        hidden_channels (int): 隐藏层通道数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = SimulationScoreHead(in_channels=256)
        >>> score = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        hidden_channels: int = 128,
        task_loss_weight: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.task_loss_weight = task_loss_weight

        self.score_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            torch.Tensor: 仿真评分 [B, 1]
        """
        feat = x.mean(dim=[2, 3]) if x.dim() == 4 else x
        return self.score_mlp(feat)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算仿真评分损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B = x.shape[0]
        device = x.device

        gt_score = torch.ones(B, 1, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_sim_score'):
                    gt_score[i] = sample.gt_sim_score

        score_loss = F.mse_loss(pred, gt_score)
        return {'sim_score_loss': score_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行仿真评分预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'sim_score': pred[i]} for i in range(x.shape[0])]


@MODELS.register_module()
class OccHead(BaseModule):
    """占据网络头（Occupancy Head）。

    该头用于预测3D占据网格，表示空间中每个体素是否被占据及类别。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 占据类别数
        task_loss_weight (float): 任务损失权重
        focal_alpha (float): Focal Loss alpha 参数
        focal_gamma (float): Focal Loss gamma 参数

    Examples:
        >>> head = OccHead(in_channels=256, num_classes=18)
        >>> pred = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 18,
        task_loss_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.occ_head = nn.Sequential(
            nn.Conv3d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // 2, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, D, H, W]

        Returns:
            torch.Tensor: 占据预测结果 [B, num_classes, D, H, W]
        """
        return self.occ_head(x)

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算占据网络损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B = pred.shape[0]
        D, H, W = pred.shape[2], pred.shape[3], pred.shape[4]
        device = x.device

        gt_occ = torch.zeros(B, D, H, W, dtype=torch.long, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_occ'):
                    gt = sample.gt_occ
                    if gt.shape[-3:] != (D, H, W):
                        gt = F.interpolate(
                            gt.unsqueeze(1).float(), size=(D, H, W), mode='nearest'
                        ).squeeze(1).long()
                    gt_occ[i] = gt

        ce_loss = F.cross_entropy(pred, gt_occ, ignore_index=255)

        pred_soft = F.softmax(pred, dim=1)
        valid_mask = (gt_occ != 255).unsqueeze(1)
        if valid_mask.any():
            gt_onehot = F.one_hot(gt_occ.clamp(0, self.num_classes - 1), self.num_classes).permute(0, 4, 1, 2, 3).float()
            pt = (pred_soft * gt_onehot * valid_mask).sum(dim=1, keepdim=True)
            focal_weight = self.focal_alpha * (1 - pt) ** self.focal_gamma
            focal_loss = (-focal_weight * F.log_softmax(pred, dim=1) * gt_onehot * valid_mask).sum() / valid_mask.sum().clamp(min=1)
        else:
            focal_loss = ce_loss * 0

        occ_loss = ce_loss + 0.5 * focal_loss
        return {'occ_loss': occ_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行占据网络预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'occ_pred': pred[i].argmax(dim=0)} for i in range(x.shape[0])]


@MODELS.register_module()
class Cyc2DHead(BaseModule):
    """2D检测头（Cycle 2D Head）。

    该头用于透视视图（PV）下的2D目标检测。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 检测类别数
        task_loss_weight (float): 任务损失权重
        focal_alpha (float): Focal Loss alpha 参数
        focal_gamma (float): Focal Loss gamma 参数

    Examples:
        >>> head = Cyc2DHead(in_channels=256, num_classes=10)
        >>> pred = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 10,
        task_loss_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.task_loss_weight = task_loss_weight
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_classes, 1),
        )
        self.reg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 4, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            Dict[str, torch.Tensor]: 包含分类和回归预测的字典
        """
        return {'cls': self.cls_head(x), 'reg': self.reg_head(x)}

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算2D检测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B, _, H, W = pred['cls'].shape
        device = x.device

        gt_cls = torch.zeros(B, H, W, dtype=torch.long, device=device)
        gt_reg = torch.zeros(B, 4, H, W, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_2d_cls'):
                    gt_cls[i] = sample.gt_2d_cls
                if hasattr(sample, 'gt_2d_reg'):
                    gt_reg[i] = sample.gt_2d_reg

        cls_pred = pred['cls']
        gt_onehot = F.one_hot(gt_cls.clamp(0, self.num_classes), self.num_classes + 1)[..., :self.num_classes]
        gt_onehot = gt_onehot.permute(0, 3, 1, 2).float()
        bce = F.binary_cross_entropy_with_logits(cls_pred, gt_onehot, reduction='none')
        pt = torch.exp(-bce)
        cls_loss = (self.focal_alpha * (1 - pt) ** self.focal_gamma * bce).mean()

        fg_mask = (gt_cls > 0).float().unsqueeze(1)
        reg_loss = F.smooth_l1_loss(pred['reg'] * fg_mask, gt_reg * fg_mask, reduction='sum') / fg_mask.sum().clamp(min=1)

        total_loss = cls_loss + reg_loss
        return {'cyc2d_loss': total_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行2D检测预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'cyc2d_pred': {'cls': pred['cls'][i], 'reg': pred['reg'][i]}} for i in range(x.shape[0])]


@MODELS.register_module()
class LiDARLandHead(BaseModule):
    """LiDAR车道线检测头。

    该头用于基于 LiDAR 点云的车道线检测任务。

    Args:
        in_channels (int): 输入特征通道数
        num_classes (int): 车道线类别数
        num_lane_points (int): 每条车道线的采样点数
        task_loss_weight (float): 任务损失权重

    Examples:
        >>> head = LiDARLandHead(in_channels=256, num_classes=5)
        >>> pred = head(features)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 5,
        num_lane_points: int = 20,
        task_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_lane_points = num_lane_points
        self.task_loss_weight = task_loss_weight

        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, num_classes, 1),
        )
        self.reg_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """前向传播。

        Args:
            x (torch.Tensor): 输入特征张量 [B, C, H, W]

        Returns:
            Dict[str, torch.Tensor]: 包含分类和回归预测的字典
        """
        return {'cls': self.cls_head(x), 'reg': self.reg_head(x)}

    def loss(self, x: torch.Tensor, data_samples: List) -> Dict[str, torch.Tensor]:
        """计算车道线检测损失。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典
        """
        pred = self.forward(x)
        B, _, H, W = pred['cls'].shape
        device = x.device

        gt_cls = torch.zeros(B, H, W, dtype=torch.long, device=device)
        gt_reg = torch.zeros(B, 2, H, W, device=device)
        if data_samples is not None:
            for i, sample in enumerate(data_samples):
                if hasattr(sample, 'gt_lane_cls'):
                    gt_cls[i] = sample.gt_lane_cls
                if hasattr(sample, 'gt_lane_reg'):
                    gt_reg[i] = sample.gt_lane_reg

        cls_loss = F.cross_entropy(pred['cls'], gt_cls, ignore_index=255)

        fg_mask = (gt_cls > 0).float().unsqueeze(1)
        reg_loss = F.smooth_l1_loss(pred['reg'] * fg_mask, gt_reg * fg_mask, reduction='sum') / fg_mask.sum().clamp(min=1)

        total_loss = cls_loss + reg_loss
        return {'lidar_land_loss': total_loss * self.task_loss_weight}

    def predict(self, x: torch.Tensor, data_samples: List) -> List:
        """执行车道线检测预测。

        Args:
            x (torch.Tensor): 输入特征张量
            data_samples (List): 数据样本列表

        Returns:
            List: 预测结果列表
        """
        pred = self.forward(x)
        return [{'lidar_land_pred': {'cls': pred['cls'][i].argmax(dim=0), 'reg': pred['reg'][i]}} for i in range(x.shape[0])]
