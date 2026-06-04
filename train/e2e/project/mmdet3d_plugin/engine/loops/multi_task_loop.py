"""多任务训练循环模块。

该模块实现了 MultiTaskTrainLoop 类，重写 MMEngine 的 EpochBasedTrainLoop.run_epoch 方法，
支持从 MultiTaskDataLoader 依次读取每个任务的数据，并将任务名和数据一起传给 Model 进行训练。

主要功能:
    - 重写 run_epoch 实现多任务轮流训练
    - 依次从 MultiTaskDataLoader 获取每个任务的数据
    - 调用 model.train_step(data, task_name) 执行单任务前向/反向传播
    - 所有任务执行完后统一进行优化器参数更新
"""
from typing import Dict, Optional, Union

import torch
from mmengine.runner import BaseLoop, EpochBasedTrainLoop
from mmengine.registry import LOOPS


@LOOPS.register_module()
class MultiTaskTrainLoop(EpochBasedTrainLoop):
    """多任务训练循环类。

    该类继承自 MMEngine 的 EpochBasedTrainLoop，重写了 run_epoch 方法以支持多任务训练。
    每个 epoch 中，依次从 MultiTaskDataLoader 获取每个任务的数据，
    调用 model.train_step(data, task_name) 执行单任务的前向/反向传播。

    Args:
        runner: Runner 实例
        dataloader (Union[Dict, torch.utils.data.DataLoader]): 数据加载器，应为 MultiTaskDataLoader 实例
        max_epochs (int): 最大训练 epoch 数
        val_begin (int): 开始验证的 epoch
        val_interval (int): 验证间隔
        dynamic_intervals (Optional[list]): 动态间隔配置

    Examples:
        >>> loop = MultiTaskTrainLoop(
        ...     runner=runner,
        ...     dataloader=multi_task_dataloader,
        ...     max_epochs=20,
        ...     val_interval=1,
        ... )
        >>> loop.run()
    """

    def __init__(
        self,
        runner,
        dataloader: Union[Dict, torch.utils.data.DataLoader],
        max_epochs: int,
        val_begin: int = 1,
        val_interval: int = 1,
        dynamic_intervals: Optional[list] = None,
    ):
        super().__init__(runner, dataloader, max_epochs, val_begin, val_interval, dynamic_intervals)

        # 假设 Runner 已将字典配置转换为 MultiTaskDataLoader
        if hasattr(self.dataloader, 'task_names'):
            self.task_names = self.dataloader.task_names
        else:
            # 兼容模式：如果 Runner 未处理，这里回退到字典处理
            self.task_names = list(dataloader.keys()) if isinstance(dataloader, dict) else ['default']

    def run_epoch(self):
        """执行一个训练 epoch。

        重写父类方法，实现多任务轮流训练。
        每个 iteration 中，依次从 MultiTaskDataLoader 获取每个任务的数据，
        调用 model.train_step 执行单任务的前向/反向传播。
        """
        self.runner.call_hook('before_train_epoch')
        self.runner.model.train()

        for idx in range(len(self.dataloader)):
            self.run_iter(idx)

        self.runner.call_hook('after_train_epoch')
        self._epoch += 1

    def run_iter(self, idx):
        """执行一个训练 iteration。

        在该 iteration 中，依次处理所有任务的数据。
        每个任务独立执行前向传播、损失计算和反向传播。
        所有任务执行完毕后，统一进行优化器参数更新。

        Args:
            idx (int): 当前 iteration 索引
        """
        self.runner.call_hook('before_train_iter', batch_idx=idx)

        all_task_losses = {}
        for task_name in self.task_names:
            task_data = self.dataloader.get_task_data(task_name)

            with self.runner.optim_wrapper.optim_context(self.runner.model):
                # train_step 现在只执行 backward，梯度会累积
                losses = self.runner.model.train_step(task_data, self.runner.optim_wrapper, task_name)

            for k, v in losses.items():
                all_task_losses[f'{task_name}_{k}'] = v

        # 所有任务执行完毕后，统一更新参数并清零梯度
        self.runner.optim_wrapper.step()
        self.runner.optim_wrapper.zero_grad()

        self.runner.call_hook(
            'after_train_iter',
            batch_idx=idx,
            outputs=all_task_losses,
        )
        self._iter += 1
