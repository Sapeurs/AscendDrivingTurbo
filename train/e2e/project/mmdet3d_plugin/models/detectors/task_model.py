"""Task 模型实现。

该模块实现了 TaskModel 类，用于封装单个任务的模型结构。
TaskModel 包含特征提取器（backbone + encoder）和多个任务头（heads），
支持通过配置引用共享模块。

主要功能:
    - 封装单个任务的特征提取和任务头
    - 支持共享模块引用（如共享 Image Backbone、BEV Encoder）
    - 支持多种特征提取器（image_backbone、bev_encoder、pv_encoder、lidar_encoder）
    - 支持多个任务头组合
"""
from typing import Dict, List, Optional, Union

import torch
from mmengine.model import BaseModule
from torch import nn

from project.mmdet3d_plugin.dataset import E2EDataSample
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class TaskModel(BaseModule):
    """Task 模型类。

    该类封装单个任务的完整模型结构，包括特征提取器和任务头。
    支持通过配置引用共享模块，避免重复实例化。

    Args:
        shared_modules (Optional[nn.ModuleDict]): 共享模块字典
        image_backbone (Optional[dict]): Image Backbone 配置
        bev_encoder (Optional[dict]): BEV 编码器配置
        pv_encoder (Optional[dict]): PV 编码器配置
        lidar_encoder (Optional[dict]): LiDAR 编码器配置
        heads (Optional[Dict[str, dict]]): 任务头配置字典
        task_loss_weight (Optional[Dict[str, float]]): 任务损失权重字典
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> task = dict(
        ...     type='MoTask',
        ...     image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone'),
        ...     bev_encoder=dict(type='BEVFormerEncoder', shared=True, shared_name='bev_encoder'),
        ...     heads=dict(
        ...         mo_head=dict(type='MotionHead', in_channels=256),
        ...         map_head=dict(type='MapHead', in_channels=256),
        ...     ),
        ...     task_loss_weight=dict(mo=1.0, map=1.0),
        ... )
    """

    def __init__(
        self,
        shared_modules: Optional[nn.ModuleDict] = None,
        image_backbone: Optional[dict] = None,
        bev_encoder: Optional[dict] = None,
        pv_encoder: Optional[dict] = None,
        lidar_encoder: Optional[dict] = None,
        heads: Optional[Dict[str, dict]] = None,
        task_loss_weight: Optional[Dict[str, float]] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)

        self.shared_modules = shared_modules

        if image_backbone is not None:
            if 'shared' in image_backbone and image_backbone['shared']:
                module_name = image_backbone.get('shared_name', 'image_backbone')
                self.image_backbone = self.shared_modules.get(module_name)
            else:
                self.image_backbone = MODELS.build(image_backbone)
        else:
            self.image_backbone = None

        if bev_encoder is not None:
            if 'shared' in bev_encoder and bev_encoder['shared']:
                module_name = bev_encoder.get('shared_name', 'bev_encoder')
                self.bev_encoder = self.shared_modules.get(module_name)
            else:
                self.bev_encoder = MODELS.build(bev_encoder)
        else:
            self.bev_encoder = None

        if pv_encoder is not None:
            if 'shared' in pv_encoder and pv_encoder['shared']:
                module_name = pv_encoder.get('shared_name', 'pv_encoder')
                self.pv_encoder = self.shared_modules.get(module_name)
            else:
                self.pv_encoder = MODELS.build(pv_encoder)
        else:
            self.pv_encoder = None

        if lidar_encoder is not None:
            if 'shared' in lidar_encoder and lidar_encoder['shared']:
                module_name = lidar_encoder.get('shared_name', 'lidar_encoder')
                self.lidar_encoder = self.shared_modules.get(module_name)
            else:
                self.lidar_encoder = MODELS.build(lidar_encoder)
        else:
            self.lidar_encoder = None

        self.heads = nn.ModuleDict()
        if heads is not None:
            for head_name, head_cfg in heads.items():
                self.heads[head_name] = MODELS.build(head_cfg)

        self.task_loss_weight = task_loss_weight or {}

    def extract_feat(self, inputs: torch.Tensor) -> torch.Tensor:
        """提取输入数据的特征。

        依次通过 image_backbone 和对应的 encoder（bev/pv/lidar）提取特征。

        Args:
            inputs (torch.Tensor): 输入张量

        Returns:
            torch.Tensor: 提取的特征张量
        """
        if self.image_backbone is not None:
            x = self.image_backbone(inputs)
        else:
            x = inputs

        if self.bev_encoder is not None:
            x = self.bev_encoder(x)
        elif self.pv_encoder is not None:
            x = self.pv_encoder(x)
        elif self.lidar_encoder is not None:
            x = self.lidar_encoder(x)

        return x

    def forward(
        self,
        inputs: torch.Tensor,
        data_samples: Optional[List[E2EDataSample]] = None,
        mode: str = 'tensor',
    ):
        """前向传播接口，支持三种模式。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表
            mode (str): 前向传播模式，可选 'tensor'、'predict'、'loss'

        Returns:
            根据模式返回不同类型的结果
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples)
        elif mode == 'predict':
            return self.predict(inputs, data_samples)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples)
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def loss(
        self, inputs: torch.Tensor, data_samples: Optional[List[E2EDataSample]] = None
    ) -> Dict[str, torch.Tensor]:
        """计算任务损失。

        依次通过所有任务头计算损失，并根据配置的权重进行加权。

        Args:
            inputs (torch.Tensor): 输入特征张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表

        Returns:
            Dict[str, torch.Tensor]: 损失字典，键为 '{head_name}_{loss_name}'，值为加权后的损失
        """
        feats = self.extract_feat(inputs)
        losses = {}
        for head_name, head in self.heads.items():
            head_losses = head.loss(feats, data_samples)
            weight = self.task_loss_weight.get(head_name, 1.0)
            for k, v in head_losses.items():
                losses[f'{head_name}_{k}'] = v * weight
        return losses

    def predict(
        self, inputs: torch.Tensor, data_samples: Optional[List[E2EDataSample]] = None
    ) -> Dict[str, List]:
        """执行任务预测。

        依次通过所有任务头进行预测。

        Args:
            inputs (torch.Tensor): 输入特征张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表

        Returns:
            Dict[str, List]: 预测结果字典，键为任务头名称，值为预测结果列表
        """
        feats = self.extract_feat(inputs)
        results = {}
        for head_name, head in self.heads.items():
            results[head_name] = head.predict(feats, data_samples)
        return results

    def _forward(
        self, inputs: torch.Tensor, data_samples: Optional[List[E2EDataSample]] = None
    ) -> torch.Tensor:
        """执行前向传播，返回原始特征张量。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表

        Returns:
            torch.Tensor: 特征张量
        """
        return self.extract_feat(inputs)
