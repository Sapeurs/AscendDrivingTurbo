#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NoneDataPreprocessor — NPU 专用空操作数据预处理器

用途：
  替换 mmengine 默认的 BaseDataPreprocessor，使其不在主训练线程做 H2D 传输。
  实际的 H2D 转移由 async_prefetch 在异步线程 + 独立 Stream 中完成。

注册方式：
  通过 @MODELS.register_module() 注册，在配置文件中引用：
    data_preprocessor = dict(type="NoneDataPreprocessor")

适用平台：
  - NPU (910B)：主要目标平台
  - GPU：同样适用（需将 npu 替换为 cuda）

使用条件：
  仅当 IS_NPU_AVAILABLE 为 True 时注册。
  GPU 环境保持 mmengine 默认行为（data_preprocessor=None）。
"""

from typing import Union
import torch
from torch import nn

# 根据实际使用的 registry 选择导入方式
# mmengine 标准方式：
from mmengine.registry import MODELS
# 或者项目自定义 registry：
# from project.registry import MODELS

IS_NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()


if IS_NPU_AVAILABLE:
    @MODELS.register_module()
    class NoneDataPreprocessor(nn.Module):
        """NPU 专用空操作 DataPreprocessor。

        设计动机：
          mmengine 的 BaseModel 在 train_step/val_step 中会自动调用
          data_preprocessor(data) 将数据搬到 GPU。但在 NPU 训练中，
          我们希望将这个 H2D 操作放到异步线程中执行，与训练计算重叠。

          NoneDataPreprocessor 的作用是"拦截"mmengine 的默认行为，
          让数据原样通过（已经在异步线程中完成了 H2D），
          避免主线程再做一次同步的 H2D 传输。

        前向传播：
          直接返回输入数据，不做任何处理。
          数据已经在 async_prefetch 中通过 BaseDataPreprocessor 完成了 H2D。

        参数:
            data (dict): 输入数据字典，包含 img, data_metas 等字段。
                在 NPU 模式下，这些数据已经在异步线程中被搬到了 NPU 上。
            training (bool): 是否处于训练模式。默认 False。

        返回:
            dict: 原样返回输入数据。
        """
        def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
            return data  # type: ignore
