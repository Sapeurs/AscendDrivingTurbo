"""多任务 DataLoader 模块。

该模块实现了 MultiTaskDataLoader 类，用于封装多个任务的独立 DataLoader。
MultiTaskDataLoader 提供按任务名获取数据的接口，自动处理迭代器管理，
支持不同任务 DataLoader 的循环采样。

主要功能:
    - 封装多个任务的独立 DataLoader
    - 提供 get_task_data(task_name) 接口按任务名获取数据
    - 自动处理迭代器重置，支持无限循环采样
    - 支持获取所有任务的数据
"""
from typing import Dict, Iterator, Optional, Union

import torch
from torch.utils.data import DataLoader


class MultiTaskDataLoader:
    """多任务 DataLoader 类。

    该类封装多个任务的独立 DataLoader，提供统一的接口来管理多个数据流。
    每个任务拥有独立的 DataLoader 和迭代器，支持按任务名获取数据。

    Args:
        dataloaders (Dict[str, DataLoader]): 任务名到 DataLoader 的映射字典

    Attributes:
        dataloaders (Dict[str, DataLoader]): 任务 DataLoader 字典
        task_names (List[str]): 任务名称列表
        iterators (Dict[str, Iterator]): 任务迭代器字典

    Examples:
        >>> dataloaders = {
        ...     'mo_task': mo_dataloader,
        ...     'occ_task': occ_dataloader,
        ... }
        >>> multi_task_dl = MultiTaskDataLoader(dataloaders)
        >>> mo_data = multi_task_dl.get_task_data('mo_task')
    """

    def __init__(self, dataloaders: Dict[str, DataLoader]):
        self.dataloaders = dataloaders
        self.task_names = list(dataloaders.keys())
        self.iterators: Dict[str, Iterator] = {}
        self._init_iterators()

    def _init_iterators(self):
        """初始化所有任务的迭代器。

        为每个任务的 DataLoader 创建迭代器。
        """
        for task_name, dataloader in self.dataloaders.items():
            self.iterators[task_name] = iter(dataloader)

    def get_task_data(self, task_name: str) -> dict:
        """获取指定任务的下一个批次数据。

        自动处理迭代器重置，当某个任务的迭代器耗尽时自动重新创建。

        Args:
            task_name (str): 任务名称

        Returns:
            dict: 该任务的下一个批次数据

        Raises:
            KeyError: 当任务名不存在时抛出
        """
        if task_name not in self.iterators:
            raise KeyError(f'Task {task_name} not found in MultiTaskDataLoader')

        try:
            data = next(self.iterators[task_name])
        except StopIteration:
            self.iterators[task_name] = iter(self.dataloaders[task_name])
            data = next(self.iterators[task_name])

        return data

    def get_all_task_data(self) -> Dict[str, dict]:
        """获取所有任务的下一个批次数据。

        Returns:
            Dict[str, dict]: 任务名到批次数据的映射字典
        """
        return {task_name: self.get_task_data(task_name) for task_name in self.task_names}

    def __len__(self) -> int:
        """返回最大 DataLoader 的长度。

        Returns:
            int: 最大 DataLoader 的批次数量
        """
        return max(len(dl) for dl in self.dataloaders.values())

    def reset(self):
        """重置所有任务的迭代器。

        重新创建所有任务的迭代器，从头开始迭代。
        """
        self._init_iterators()
