"""损失函数模块。

该模块实现了各种损失函数，用于不同任务的损失计算。

包含的损失函数:
    - FocalLoss: Focal Loss，用于处理类别不平衡问题
    - SmoothL1Loss: Smooth L1 Loss，用于回归任务
"""
import torch
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class FocalLoss(nn.Module):
    """Focal Loss 损失函数。

    Focal Loss 是为了解决目标检测中极端类别不平衡问题而设计的损失函数。
    通过添加调制因子 (1 - p_t)^γ 来降低易分类样本的权重，使模型更关注难分类样本。

    Args:
        alpha (float): 类别权重因子，用于平衡正负样本
        gamma (float): 聚焦参数，控制易分类样本的权重衰减程度
        reduction (str): 损失缩减方式，可选 'mean'、'sum'、'none'

    Examples:
        >>> loss_fn = FocalLoss(alpha=0.25, gamma=2.0, reduction='mean')
        >>> loss = loss_fn(pred, target)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算 Focal Loss。

        Args:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值

        Returns:
            torch.Tensor: Focal Loss 值
        """
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


@MODELS.register_module()
class SmoothL1Loss(nn.Module):
    """Smooth L1 Loss 损失函数。

    Smooth L1 Loss 是 L1 Loss 和 L2 Loss 的结合，在误差较小时使用 L2，
    在误差较大时使用 L1，对异常值更鲁棒。

    Args:
        beta (float): 阈值参数，控制 L1 和 L2 的切换点
        reduction (str): 损失缩减方式，可选 'mean'、'sum'、'none'

    Examples:
        >>> loss_fn = SmoothL1Loss(beta=1.0, reduction='mean')
        >>> loss = loss_fn(pred, target)
    """

    def __init__(self, beta: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算 Smooth L1 Loss。

        Args:
            pred (torch.Tensor): 预测值
            target (torch.Tensor): 目标值

        Returns:
            torch.Tensor: Smooth L1 Loss 值
        """
        loss = nn.functional.smooth_l1_loss(pred, target, beta=self.beta, reduction=self.reduction)
        return loss
