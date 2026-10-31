# -*- coding: utf-8 -*-
"""共享内核：目前只有配置 bean（`core/config.py`）。

放在这里的理由：`ModelConfig` / `TrainConfig` / `InferConfig` / `RewardConfig` /
`GRPOConfig` 是**全项目共享的数据类**，不属于 models、data 或 reward 任何单一包，
且只依赖标准库（`dataclasses` / `typing`），没有任何内部 import —— 是依赖图上的叶子，
谁都可以安全地引用它。
"""