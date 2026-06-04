# Proposal: E2E 训练框架

## Why
自动驾驶端到端模型需要一个灵活、模块化的训练框架，能够组合不同的感知模态（BEV、PV、LiDAR）并支持自定义训练行为。现有的框架如 UniAD 与特定架构紧密耦合。我们需要一个可复用的框架，能够：
1. 采用分层配置架构：特征提取(feat) -> 任务头(head) -> 任务组合(task) -> 训练入口配置(entry.py 包含 model.py)
2. 支持多任务独立数据加载器，每个 Task 拥有独立的数据流
3. 实现不同 Task 之间的模块共享机制，避免重复计算（如共享 Image Backbone）
4. 实现统一优化器更新机制：在 `run_epoch` 中轮流执行各 Task 的前向/反向传播，累积梯度后统一更新
5. `E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在训练循环中处理
6. 遵循 mmdetection3d 的代码组织规范，将核心实现放在 `project/mmdet3d_plugin/` 目录下
7. 遵循 MMEngine 规范，与 OpenMMLab 生态系统保持一致
8. 配置目录职责清晰：feat(特征生成)、head(任务头)、task(端到端任务组合)、e2e(本次训练配置，包含 model.py 和 entry.py)

## What
构建一个完整的训练框架，包含：
1. **分层配置系统**: feat(特征生成)、head(任务头)、task(任务组合)、e2e/<训练配置>/(model.py + entry.py)
2. **注册表系统**: 为模型、数据集、钩子和变换提供自定义注册表
3. **多任务模型组合**: `E2EBaseModel` 支持自由组合多个 Task，不同 Task 可共享底层模块，每次 forward 只处理一个任务
4. **模块共享机制**: 通过配置指定共享模块，在多个 Task 间复用特征提取结果
5. **多数据流训练循环**: 重写 `build_dataloader` 返回 `MultiTaskDataLoader`，重写 `EpochBasedTrainLoop.run_epoch` 实现多任务轮流训练
6. **代码组织**: 核心实现放在 `project/mmdet3d_plugin/`，按 dataset、engine、models、loss 分类。`E2EDataSample` 数据结构属于 dataset 功能范围，放在 `dataset/` 目录下。
7. **训练脚本**: `tools/train.py` 入口及单/多节点分布式训练脚本
8. **标准文档**: 所有类添加标准文档字符串说明

## Impact
- `tools/` 目录存放训练/测试脚本
- `project/` 目录存放配置和核心代码
- `project/configs/` 存放所有配置文件
- `project/configs/e2e/` 存放最终训练总配置，每个训练配置一个目录，包含 `model.py` 和 `entry.py`（**原根目录 `configs/model.py` 已删除，功能合并至此**）
- `project/configs/head/` 包含 `map/` 和 `pnc/` 目录
- `project/mmdet3d_plugin/models/dense_heads/` 存放任务头实现
- `project/mmdet3d_plugin/dataset/` 存放数据集和数据样本结构 (`e2e_data_sample.py`)
- `project/mmdet3d_plugin/` 存放核心实现代码
- `test/` 目录存放测试代码
- 对现有项目无影响；这是一个独立的框架
- 可用作任何端到端自动驾驶模型的基础
