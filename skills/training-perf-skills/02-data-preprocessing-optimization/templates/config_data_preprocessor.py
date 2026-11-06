#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件 data_preprocessor 模板

用途：
  在训练配置文件中设置 data_preprocessor，
  NPU 使用 PassthroughDataPreprocessor，GPU 保持默认。

使用方式：
  将此代码复制到训练配置文件（如 configs/xxx/xxx.py）中，
  在 model 字典中引用 data_preprocessor_。

注意事项：
  1. PassthroughDataPreprocessor 必须先在模型文件中注册（通过 @MODELS.register_module()）
  2. 仅当 NPU_AVAILABLE 为 True 时才使用 PassthroughDataPreprocessor
  3. GPU 环境保持 data_preprocessor=None（mmengine 自动创建 BaseDataPreprocessor）
"""

import torch

NPU_AVAILABLE = hasattr(torch, "npu") and torch.npu.is_available()

# === data_preprocessor 配置 ===
# 如果 data_preprocessor 为 None，mmengine 会在 GPU 上调用默认的数据预处理器。
# 对于 NPU，我们使用 PassthroughDataPreprocessor（空操作），
# 实际的 H2D 转移由 async_prefetch 在异步线程中完成。
# 这样可以避免主线程的同步 H2D 阻塞，提升训练性能。

if NPU_AVAILABLE:
    # NPU 模式：使用空操作预处理器
    data_preprocessor_ = dict(type="PassthroughDataPreprocessor")
else:
    # GPU 模式：保持默认（None = mmengine 自动创建 BaseDataPreprocessor）
    data_preprocessor_ = None

# === model 配置示例 ===
model = dict(
    type="<目标仓库原模型类名，保持不变>",
    # 将 data_preprocessor_ 传入模型
    data_preprocessor=data_preprocessor_,
    # ... 其余配置参数 ...
    img_backbone=dict(...),
    img_neck=dict(...),
    # ...
)

# === 说明 ===
# 1. PassthroughDataPreprocessor 的注册：
#    在模型文件（如 project/models/xxx/xxx.py）中：
#
#    if NPU_AVAILABLE:
#        @MODELS.register_module()
#        class PassthroughDataPreprocessor(nn.Module):
#            def forward(self, data: dict, training: bool = False):
#                return data
#
# 2. async_prefetch 的实现：
#    在训练 Loop 文件（如 engine/loops/train_loop.py）中：
#    - __init__ 中初始化 ThreadPoolExecutor、BaseDataPreprocessor、NPU Stream
#    - npu_run_epoch 中实现异步预取逻辑
#
# 3. 模型训练入口（mmengine 约定为 forward_train，或重写的 forward/loss）的适配：
#    在模型文件中，消费预取线程搬好的元数据（键名以步骤 0 诊断 + 循环侧
#    cast_metadata 配置为准，以下为占位示意）：
#
#    if NPU_AVAILABLE and "<预取产物键>" in data:
#        data["<原消费键>"] = data["<预取产物键>"]   # plain dict，铁律 7
#    else:
#        # GPU 模式 / 预取未启用：原有的同步处理逻辑（fallback）
#        ...
