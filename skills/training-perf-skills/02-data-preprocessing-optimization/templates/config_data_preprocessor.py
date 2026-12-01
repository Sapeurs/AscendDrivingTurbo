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
# 1. PassthroughDataPreprocessor 的注册与实现：见 templates/passthrough_data_preprocessor.py
# 2. 异步预取 Loop 的实现：见 templates/async_prefetch_loop.py
#    （__init__ 中初始化线程池 / 真实预处理器 / NPU Stream，run_epoch 中流水化预取）
# 3. 模型训练入口（mmengine 约定为 forward_train，或重写的 forward/loss）的适配：
#    消费预取线程搬好的元数据，键名以步骤 0 诊断 + 循环侧配置为准；
#    进入模型 kwargs 的容器一律 plain dict（见 SKILL.md §11.4 铁律 7）

