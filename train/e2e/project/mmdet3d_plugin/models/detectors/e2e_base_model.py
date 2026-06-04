"""E2E 基础模型实现。

该模块实现了 E2EBaseModel 类，是端到端训练框架的核心模型类。
E2EBaseModel 支持多任务组合训练，每次 forward/loss 只处理一个任务，
多任务调度由训练循环中的 run_epoch 负责。

主要功能:
    - 支持多个 Task 的自由组合
    - 支持不同 Task 之间共享底层模块（如 Image Backbone、BEV Encoder）
    - 每次 forward/loss 只处理一个任务，通过 task_name 参数指定
    - 支持 tensor、predict、loss 三种前向传播模式
"""
from typing import Dict, List, Optional, Union

import torch
from mmengine.model import BaseModel
from torch import nn

from project.mmdet3d_plugin.dataset import E2EDataSample
from project.mmdet3d_plugin.registry import MODELS

ForwardResults = Union[Dict[str, torch.Tensor], List[E2EDataSample], torch.Tensor]


@MODELS.register_module()
class E2EBaseModel(BaseModel):
    """E2E 基础模型类。

    该类是端到端训练框架的核心模型类，支持多任务组合训练。
    每次 forward/loss 只处理一个任务，多任务调度由训练循环负责。

    Args:
        tasks (List[dict]): 任务配置列表，每个任务是一个字典，包含任务类型和配置
        shared_modules (Optional[Dict[str, dict]]): 共享模块配置字典，键为模块名，值为模块配置
        data_preprocessor (Optional[dict]): 数据预处理器配置
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> model = dict(
        ...     type='E2EBaseModel',
        ...     shared_modules=dict(
        ...         image_backbone=dict(type='ResNet', depth=50),
        ...     ),
        ...     tasks=[
        ...         dict(type='MoTask', image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone')),
        ...         dict(type='OccTask', image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone')),
        ...     ],
        ... )
    """

    def __init__(
        self,
        tasks: List[dict],
        shared_modules: Optional[Dict[str, dict]] = None,
        data_preprocessor: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.shared_modules = nn.ModuleDict()
        if shared_modules is not None:
            for module_name, module_cfg in shared_modules.items():
                self.shared_modules[module_name] = MODELS.build(module_cfg)

        self.task_names = []
        self.task_models = nn.ModuleDict()

        for task_cfg in tasks:
            task_name = task_cfg.get('type', 'UnknownTask')
            self.task_names.append(task_name)
            task_cfg['shared_modules'] = self.shared_modules
            self.task_models[task_name] = MODELS.build(task_cfg)

    def forward(
        self,
        inputs: torch.Tensor,
        data_samples: Optional[List[E2EDataSample]] = None,
        mode: str = 'tensor',
        task_name: Optional[str] = None,
    ) -> ForwardResults:
        """前向传播接口，支持三种模式。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表
            mode (str): 前向传播模式，可选 'tensor'、'predict'、'loss'
            task_name (Optional[str]): 任务名称，指定要处理的任务

        Returns:
            ForwardResults: 根据模式返回不同类型的结果
                - mode='loss': 返回损失字典
                - mode='predict': 返回预测结果列表
                - mode='tensor': 返回原始张量输出
        """
        if mode == 'loss':
            return self.loss(inputs, data_samples, task_name)
        elif mode == 'predict':
            return self.predict(inputs, data_samples, task_name)
        elif mode == 'tensor':
            return self._forward(inputs, data_samples, task_name)
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def loss(
        self,
        inputs: torch.Tensor,
        data_samples: Optional[List[E2EDataSample]] = None,
        task_name: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算指定任务的损失。

        该方法每次只处理一个任务，通过 task_name 参数指定。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表
            task_name (Optional[str]): 任务名称

        Returns:
            Dict[str, torch.Tensor]: 损失字典，键为损失名称，值为损失张量

        Raises:
            ValueError: 当 task_name 无效时抛出
        """
        if task_name is None or task_name not in self.task_models:
            raise ValueError(f"Invalid task_name: {task_name}")

        task_model = self.task_models[task_name]
        return task_model.loss(inputs, data_samples)

    def predict(
        self,
        inputs: torch.Tensor,
        data_samples: Optional[List[E2EDataSample]] = None,
        task_name: Optional[str] = None,
    ) -> Dict[str, List[E2EDataSample]]:
        """执行指定任务的预测。

        该方法每次只处理一个任务，通过 task_name 参数指定。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表
            task_name (Optional[str]): 任务名称

        Returns:
            Dict[str, List[E2EDataSample]]: 预测结果字典

        Raises:
            ValueError: 当 task_name 无效时抛出
        """
        if task_name is None or task_name not in self.task_models:
            raise ValueError(f"Invalid task_name: {task_name}")

        task_model = self.task_models[task_name]
        return task_model.predict(inputs, data_samples)

    def _forward(
        self,
        inputs: torch.Tensor,
        data_samples: Optional[List[E2EDataSample]] = None,
        task_name: Optional[str] = None,
    ) -> torch.Tensor:
        """执行指定任务的前向传播，返回原始张量。

        Args:
            inputs (torch.Tensor): 输入张量
            data_samples (Optional[List[E2EDataSample]]): 数据样本列表
            task_name (Optional[str]): 任务名称

        Returns:
            torch.Tensor: 特征张量

        Raises:
            ValueError: 当 task_name 无效时抛出
        """
        if task_name is None or task_name not in self.task_models:
            raise ValueError(f"Invalid task_name: {task_name}")

        task_model = self.task_models[task_name]
        return task_model.extract_feat(inputs)

    def train_step(self, data, optim_wrapper, task_name: Optional[str] = None):
        """训练步骤，执行单任务的前向传播和反向传播。

        注意：此方法仅计算梯度并累积，不执行参数更新。
        参数更新由 MultiTaskTrainLoop 在所有任务执行完毕后统一调用。

        Args:
            data: 输入数据批次
            optim_wrapper: 优化器包装器
            task_name (Optional[str]): 任务名称

        Returns:
            dict: 日志变量字典
        """
        data = self.data_preprocessor(data, True)
        losses = self._run_forward(data, mode='loss', task_name=task_name)
        parsed_losses, log_vars = self.parse_losses(losses)
        optim_wrapper.backward(parsed_losses)
        return log_vars
