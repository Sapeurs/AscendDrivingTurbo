"""自定义训练钩子模块。

该模块实现了多种自定义训练钩子，用于在训练过程中拦截和执行自定义逻辑。

包含的钩子:
    - E2EVisualizationHook: 可视化钩子，用于训练/验证过程中的可视化
    - GradNormHook: 梯度范数监控钩子，用于监控梯度范数
    - TransferWeightHook: 权重迁移钩子，用于在模型间迁移权重
    - MemoryCheckHook: 内存检查钩子，用于检查 GPU 内存使用情况
"""
import os
from typing import Optional

import torch
from mmengine.hooks import Hook
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner

from project.mmdet3d_plugin.registry import HOOKS


@HOOKS.register_module()
class E2EVisualizationHook(Hook):
    """E2E 可视化钩子。

    该钩子用于在训练和验证过程中执行可视化操作。
    可以配置可视化间隔、任务类型和输出目录。

    Args:
        draw (bool): 是否启用可视化
        interval (int): 可视化间隔（iteration 数量）
        score_thr (float): 可视化分数阈值
        show (bool): 是否显示可视化结果
        vis_task (str): 可视化的任务名称
        test_out_dir (Optional[str]): 测试输出目录

    Examples:
        >>> hook = E2EVisualizationHook(draw=True, interval=50, vis_task='bev')
    """
    priority = 'NORMAL'

    def __init__(
        self,
        draw: bool = False,
        interval: int = 50,
        score_thr: float = 0.3,
        show: bool = False,
        vis_task: str = 'bev',
        test_out_dir: Optional[str] = None,
    ):
        self.draw = draw
        self.interval = interval
        self.score_thr = score_thr
        self.show = show
        self.vis_task = vis_task
        self.test_out_dir = test_out_dir

    def after_val_iter(
        self,
        runner: Runner,
        batch_idx: int,
        data_batch: dict,
        outputs: list,
    ) -> None:
        """验证 iteration 后回调。

        Args:
            runner (Runner): Runner 实例
            batch_idx (int): 批次索引
            data_batch (dict): 数据批次
            outputs (list): 模型输出
        """
        if not self.draw:
            return

        total_iter = runner.iter + batch_idx
        if total_iter % self.interval == 0:
            runner.logger.info(f'Visualization at iter {total_iter}')

    def after_test_iter(
        self,
        runner: Runner,
        batch_idx: int,
        data_batch: dict,
        outputs: list,
    ) -> None:
        """测试 iteration 后回调。

        Args:
            runner (Runner): Runner 实例
            batch_idx (int): 批次索引
            data_batch (dict): 数据批次
            outputs (list): 模型输出
        """
        if not self.draw:
            return

        if self.test_out_dir is not None:
            os.makedirs(self.test_out_dir, exist_ok=True)


@HOOKS.register_module()
class GradNormHook(Hook):
    """梯度范数监控钩子。

    该钩子用于监控训练过程中的梯度范数，帮助诊断训练问题。
    梯度范数过大可能表示梯度爆炸，过小可能表示梯度消失。

    Args:
        log_interval (int): 日志记录间隔（iteration 数量）

    Examples:
        >>> hook = GradNormHook(log_interval=100)
    """
    priority = 'NORMAL'

    def __init__(self, log_interval: int = 100):
        self.log_interval = log_interval

    def after_train_iter(
        self,
        runner: Runner,
        batch_idx: int,
        data_batch: Optional[dict] = None,
        outputs: Optional[dict] = None,
    ) -> None:
        """训练 iteration 后回调。

        计算并记录模型参数的梯度范数。

        Args:
            runner (Runner): Runner 实例
            batch_idx (int): 批次索引
            data_batch (Optional[dict]): 数据批次
            outputs (Optional[dict]): 模型输出
        """
        if runner.iter % self.log_interval != 0:
            return

        model = runner.model
        if is_model_wrapper(model):
            model = model.module

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        runner.logger.info(f'Iter {runner.iter}, Grad Norm: {total_norm:.4f}')


@HOOKS.register_module()
class TransferWeightHook(Hook):
    """权重迁移钩子。

    该钩子用于在每个训练 epoch 结束后，将源模型的权重迁移到目标模型。
    常用于教师-学生模型或评估模型同步。

    Args:
        source_model_attr (str): 源模型属性名
        target_model_attr (str): 目标模型属性名

    Examples:
        >>> hook = TransferWeightHook(source_model_attr='model', target_model_attr='eval_model')
    """
    priority = 'NORMAL'

    def __init__(self, source_model_attr: str = 'model', target_model_attr: str = 'eval_model'):
        self.source_model_attr = source_model_attr
        self.target_model_attr = target_model_attr

    def after_train_epoch(self, runner: Runner) -> None:
        """训练 epoch 后回调。

        将源模型的权重迁移到目标模型。

        Args:
            runner (Runner): Runner 实例
        """
        if not hasattr(runner, self.target_model_attr):
            return

        source_model = getattr(runner, self.source_model_attr)
        target_model = getattr(runner, self.target_model_attr)

        if is_model_wrapper(source_model):
            source_model = source_model.module
        if is_model_wrapper(target_model):
            target_model = target_model.module

        target_model.load_state_dict(source_model.state_dict())
        runner.logger.info(f'Transferred weights from {self.source_model_attr} to {self.target_model_attr}')


@HOOKS.register_module()
class MemoryCheckHook(Hook):
    """内存检查钩子。

    该钩子用于在每个训练 epoch 开始前检查 GPU 内存使用情况。
    当内存使用率超过阈值时发出警告。

    Args:
        threshold_gb (float): 内存使用率阈值（0-1 之间）

    Examples:
        >>> hook = MemoryCheckHook(threshold_gb=0.9)
    """
    priority = 'VERY_HIGH'

    def __init__(self, threshold_gb: float = 0.9):
        self.threshold_gb = threshold_gb

    def before_train_epoch(self, runner: Runner) -> None:
        """训练 epoch 前回调。

        检查所有 GPU 的内存使用情况，超过阈值时发出警告。

        Args:
            runner (Runner): Runner 实例
        """
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(i)
                used_gb = (total - free) / 1024 ** 3
                total_gb = total / 1024 ** 3
                usage = used_gb / total_gb
                if usage > self.threshold_gb:
                    runner.logger.warning(
                        f'GPU {i} memory usage is high: {used_gb:.2f}/{total_gb:.2f} GB ({usage*100:.1f}%)'
                    )
