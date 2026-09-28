#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
异步预取训练循环模板

用途：
  将数据加载 + 预处理 + H2D 传输放到异步线程中执行，
  与主训练循环的模型计算重叠，消除数据搬运瓶颈。

核心组件：
  1. ThreadPoolExecutor — 异步执行数据加载和预处理
  2. torch.npu.Stream()  — 独立的 NPU 事件流，用于异步 H2D
  3. BaseDataPreprocessor — 在异步流上执行实际的 H2D 传输
  4. cast_metadata        — 将元数据（map_targets）异步搬到 NPU

工作流程：
  1. __init__ 中初始化线程池、BaseDataPreprocessor、NPU Stream
  2. npu_run_epoch 中定义 async_prefetch 函数
  3. 主循环中交替执行：等待当前步完成 → 提交下一步异步任务 → 执行当前步训练

使用方式：
  1. 将此代码集成到训练 Loop 类（如 CustomTrainLoop）
  2. 在 __init__ 中添加异步预取初始化代码
  3. 在 npu_run_epoch 中替换原有的 enumerate(dataloader) 循环
  4. 确保模型 forward_train 中有对应的 NPU 元数据处理逻辑

依赖：
  - torch (with npu support)
  - mmengine
  - qr_npu_plugin (for MapItem, NPU-specific)
  - concurrent.futures
  - numpy
  - collections.defaultdict
"""

import concurrent.futures
import logging
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.distributed as dist
from mmengine.registry import LOOPS, MODELS
from mmengine.runner.loops import BaseLoop
from torch import nn
from torch.utils.data import DataLoader

IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

if IS_NPU_AVAILABLE:
    from qr_npu_plugin.utils import (
        MapItem,
        init_npu_precision_debugger,
        init_npu_profiler,
    )


@LOOPS.register_module()
class AsyncPrefetchTrainLoop(BaseLoop):
    """异步预取训练循环。

    核心思想：
      在 NPU 训练中，数据加载 + 预处理 + H2D 传输可能成为瓶颈。
      本 Loop 将这些操作放到异步线程中执行，与模型计算重叠，
      从而隐藏数据搬运延迟。

    架构：
      主线程:    [model.forward(step_i)] [model.forward(step_i+1)]
      异步线程:  [load+preprocess+H2D(step_i+1)] [load+preprocess+H2D(step_i+2)]

    关键参数：
      max_workers (int): 线程池大小。默认 2。
        - 1: 单线程，可能不够用
        - 2: 推荐值，一个加载数据，一个做预处理
        - >2: 通常不需要，反而增加内存开销

    注意事项：
      1. BaseDataPreprocessor 需要在 NPU 上创建（.npu()）
      2. cast_metadata 使用 non_blocking=True 实现异步传输
      3. MapItem 是 NPU 平台特有的数据结构，GPU 平台需要替换
    """

    def __init__(
        self,
        runner,
        dataloader: Union[DataLoader, Dict],
        max_epochs: int,
        val_begin: int = 1,
        val_interval: int = 1,
        dynamic_intervals: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(runner, dataloader)
        self._max_epochs = int(max_epochs)
        self._max_iters = self._max_epochs * len(self.dataloader)
        self._epoch = 0
        self._iter = 0
        self.val_begin = val_begin
        self.val_interval = val_interval
        self.stop_training = False

        # === 异步预取初始化 ===
        if IS_NPU_AVAILABLE:
            # 创建线程池
            self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

            # 在 NPU 上创建用于异步 H2D 的 DataPreprocessor
            self.data_preprocessor = MODELS.build(
                dict(type="BaseDataPreprocessor")
            ).npu()

            # 创建独立的 NPU 事件流
            self.stream = torch.npu.Stream()

            # NPU 性能分析工具（可选）
            self.npu_profiler = init_npu_profiler()
            self.npu_debugger = init_npu_precision_debugger(self.runner.model)

    @property
    def max_epochs(self):
        return self._max_epochs

    @property
    def max_iters(self):
        return self._max_iters

    @property
    def epoch(self):
        return self._epoch

    @property
    def iter(self):
        return self._iter

    def run(self) -> torch.nn.Module:
        """启动训练。"""
        self.runner.call_hook("before_train")

        # SyncBatchNorm 转换
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self.runner.model = nn.SyncBatchNorm.convert_sync_batchnorm(
                self.runner.model
            )

        while self._epoch < self._max_epochs and not self.stop_training:
            if IS_NPU_AVAILABLE:
                self.npu_run_epoch()
            else:
                self.run_epoch()

            self._decide_current_val_interval()
            if (
                self.runner.val_loop is not None
                and self._epoch >= self.val_begin
                and self._epoch % self.val_interval == 0
            ):
                self.runner.val_loop.run()

        self.runner.call_hook("after_train")
        return self.runner.model

    def npu_run_epoch(self) -> None:
        """NPU 异步预取训练循环。

        核心逻辑：
          1. 定义 async_prefetch 函数，封装数据加载 + 预处理 + H2D
          2. 主循环中交替执行：等待当前步 → 提交下一步 → 执行当前步
          3. 异步任务在独立线程 + 独立 Stream 中执行

        性能收益：
          - 数据搬运时间被异步隐藏
          - NPU 利用率显著提升
          - step 总时间下降 5~15%（取决于数据搬运占比）
        """
        self.runner.call_hook("before_train_epoch")
        self.runner.model.train()

        if IS_NPU_AVAILABLE and self.npu_profiler:
            self.npu_profiler.start()

        # === 异步预取函数 ===
        def async_prefetch(dataloader_iter):
            """异步预取下一批数据。

            在独立线程中执行：
              1. 从 DataLoader 加载数据（CPU）
              2. BaseDataPreprocessor 执行 H2D（NPU Stream）
              3. cast_metadata 搬运元数据（non_blocking）

            返回:
              Future 对象，结果为 (idx, data_batch) 或 (None, None)
            """

            def cast_metadata(data_):
                """将元数据从 CPU/numpy 搬到 NPU。

                使用 non_blocking=True 实现异步传输。
                结果存入 data_['metadata_npu']。

                参数:
                  data_ (dict): 数据字典，包含 img, data_metas 等。
                """

                def to_device(v, device):
                    if isinstance(v, np.ndarray):
                        return torch.from_numpy(v).to(device, non_blocking=True)
                    elif isinstance(v, torch.Tensor):
                        return v.to(device, non_blocking=True)
                    return v

                device = data_["img"].device
                if device == "cuda":
                    device = "npu"

                targets_list = defaultdict(list)
                for meta in data_["data_metas"]:
                    map_targets = meta.metainfo["map_targets"]
                    for key, value in map_targets.items():
                        if isinstance(value, list):
                            for v in value:
                                targets_list[key].append(to_device(v, device))

                # 存入 MapItem 列表，供模型 forward_train 使用
                data_["metadata_npu"] = [
                    MapItem(k, v) for k, v in targets_list.items()
                ]

            def _prefetch():
                """实际执行预取的函数（在线程池中运行）。"""
                try:
                    with torch.npu.stream(self.stream):
                        idx, data_batch = next(dataloader_iter)
                        # BaseDataPreprocessor 在异步流上做 H2D
                        data_batch = self.data_preprocessor(data_batch, True)
                        # 元数据异步搬运
                        cast_metadata(data_batch)
                        return idx, data_batch
                except StopIteration:
                    return None, None

            return self.executor.submit(_prefetch)

        # === 主训练循环 ===
        dataloader = enumerate(self.dataloader)
        epoch_length = len(self.dataloader)

        # 提交第一个异步任务
        future = async_prefetch(dataloader)

        while True:
            # 等待当前批次完成
            cur_idx, cur_data_batch = future.result()

            # 检查是否结束
            if cur_data_batch is None or cur_idx >= epoch_length:
                break

            # 立即提交下一个异步任务（与当前 step 的计算重叠）
            future = async_prefetch(dataloader)

            # NPU 性能分析（可选）
            if IS_NPU_AVAILABLE and self.npu_debugger:
                self.npu_debugger.start()

            # 执行当前 step 的训练
            self.run_iter(cur_idx, cur_data_batch)

            # NPU 性能分析（可选）
            if IS_NPU_AVAILABLE:
                if self.npu_profiler:
                    self.npu_profiler.step()
                if self.npu_debugger:
                    self.npu_debugger.stop()
                    self.npu_debugger.step()

        self.runner.call_hook("after_train_epoch")
        self._epoch += 1

    def run_epoch(self) -> None:
        """标准训练循环（GPU 或无异步预取时使用）。"""
        self.runner.call_hook("before_train_epoch")
        self.runner.model.train()

        epoch_length = len(self.dataloader)
        for idx, data_batch in enumerate(self.dataloader):
            if idx >= epoch_length:
                break
            self.run_iter(idx, data_batch)

        self.runner.call_hook("after_train_epoch")
        self._epoch += 1

    def run_iter(self, idx, data_batch: Sequence[dict]) -> None:
        """执行一个 step 的训练。

        参数:
          idx (int): 当前 step 索引。
          data_batch (dict): 数据批次，已经在异步线程中完成了 H2D。
        """
        self.runner.call_hook(
            "before_train_iter", batch_idx=idx, data_batch=data_batch
        )

        # 执行训练
        outputs = self.runner.model.train_step(
            data_batch, optim_wrapper=self.runner.optim_wrapper
        )

        self.runner.call_hook(
            "after_train_iter",
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs,
        )

        self._iter += 1

    def _decide_current_val_interval(self) -> None:
        """动态调整验证间隔。"""
        import bisect
        from mmengine.runner.utils import calc_dynamic_intervals

        dynamic_milestones, dynamic_intervals = calc_dynamic_intervals(
            self.val_interval, None
        )
        step = bisect.bisect(dynamic_milestones, (self.epoch + 1))
        self.val_interval = dynamic_intervals[step - 1]
