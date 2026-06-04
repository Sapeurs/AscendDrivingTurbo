# 设计文档：E2E 训练框架

## 架构概览
本框架基于 MMEngine 构建，采用分层、配置驱动的设计方法。它支持多任务训练，其中每个任务拥有独立的数据加载器（DataLoader），但共享统一的优化器更新周期。

核心架构决策：
- **单任务前向传播**：`E2EBaseModel` 每次前向传播/损失计算仅处理一个任务。多任务调度由训练循环负责。
- **模块共享**：公共模块（如 Image Backbone、BEV Encoder）仅实例化一次并在多个任务间共享，以避免冗余计算。
- **分层配置**：`feat/` -> `head/` -> `task/` -> `e2e/` 的设计允许灵活组合模型和训练设置。

## 核心组件

### 1. E2EBaseModel
- **职责**：编排多个任务，管理共享模块，并将数据路由到正确的任务模型。
- **关键特性**：
  - `shared_modules`：包含多个任务共享模块的 `nn.ModuleDict`。
  - `task_models`：包含各个 `TaskModel` 实例的 `nn.ModuleDict`。
  - `forward/loss/predict`：接收 `task_name` 参数以路由执行到特定任务。

### 2. TaskModel
- **职责**：封装单个端到端任务（如运动预测、占据预测）。
- **结构**：
  - **Backbone/Encoder**：图像 Backbone、BEV/PV/LiDAR 编码器（可共享或私有）。
  - **Heads**：多个任务头（如 `mo_head`、`map_head`、`pnc_head`）。
  - **Loss Aggregation**：计算所有头的损失并应用任务特定的权重。

### 3. MultiTaskDataLoader
- **职责**：封装多个独立的 DataLoader。
- **关键特性**：
  - 为每个任务维护独立的迭代器。
  - `get_task_data(task_name)`：返回特定任务的下一个批次数据，自动处理迭代器重置。
  - 支持无限循环采样，适应不同长度的数据集。

### 4. MultiTaskTrainLoop
- **职责**：自定义训练循环，继承自 `EpochBasedTrainLoop`。
- **工作流**：
  1. 遍历 Epoch。
  2. 在每次迭代中，遍历所有任务。
  3. 通过 `MultiTaskDataLoader` 获取数据。
  4. 调用 `model.train_step(data, optim_wrapper, task_name)`。
  5. 累积日志/指标。

## 数据流

1. **配置加载**：`entry.py` 从 `model.py` 加载模型配置，并将 `train_dataloader` 定义为任务配置的字典。
2. **模型构建**：
   - 实例化 `E2EBaseModel`。
   - 首先构建 `shared_modules`。
   - 构建每个 `TaskModel`，并接收共享模块的引用。
3. **数据加载器构建**：
   - 从任务配置字典创建 `MultiTaskDataLoader`。
4. **训练循环**：
   - 启动 `MultiTaskTrainLoop.run_epoch()`。
   - 每次迭代：
     - 遍历每个任务：
       - 获取批次数据。
       - 预处理数据。
       - 前向传播 -> 损失计算。
       - 反向传播 -> 梯度累积。
     - 优化器步长（更新所有参数，包括共享参数）。
     - 梯度清零。

## 配置系统

| 目录 | 用途 |
|-----------|---------|
| `feat/` | 特征提取配置（Image Backbone、BEV/PV/LiDAR 编码器）。 |
| `head/` | 任务头配置（运动、地图、规划、占据等）。 |
| `task/` | 任务组合：将特定特征提取器 + 任务头组合成单个任务。 |
| `e2e/` | 训练设置：组合多个任务 + 共享模块 + 数据加载器 + 优化器设置。 |

## 模块共享机制

- **定义**：共享模块在 `e2e/<config>/model.py` 的 `shared_modules` 下定义。
- **引用**：任务配置使用 `dict(type='ModuleName', shared=True, shared_name='name')` 引用共享模块。
- **实现**：`TaskModel` 检查 `shared` 标志。如果为 true，则从 `shared_modules` 获取模块，而不是构建新实例。
- **梯度流**：使用共享模块的所有任务在反向传播期间累积梯度，并在优化器步长期间统一应用。

## 目录结构

```
project/
├── configs/
│   ├── feat/           # 特征提取
│   ├── head/           # 任务头
│   ├── task/           # 任务组合
│   ├── dataloader/     # 数据加载器配置
│   └── e2e/            # 训练设置 (model.py + entry.py)
└── mmdet3d_plugin/
    ├── dataset/        # 数据集、变换、数据样本
    ├── engine/         # MultiTaskDataLoader, MultiTaskTrainLoop, Hooks
    ├── models/         # E2EBaseModel, TaskModel, Backbones, Heads, Layers
    └── loss/           # 损失函数
```
