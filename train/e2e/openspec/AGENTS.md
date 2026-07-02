# E2E 训练框架 - AI 助手指令

## 项目概述
这是一个基于 MMEngine 的端到端自动驾驶模型训练框架，支持模块化组合 BEV、PV 和 LiDAR 任务。不同 Task 之间可以共享底层模块（如 Image Backbone、BEV Encoder）。`E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在 `run_epoch` 中处理。

## 目录结构
- `tools/`: 训练/测试脚本
- `project/configs/`: 所有配置文件
  - `feat/`: 特征生成相关配置（Image Backbone、BEV/PV/LiDAR 特征提取）
  - `head/`: 各种任务头配置（bev、pv、lidar、map、pnc）
  - `task/`: 将各种任务头组成一个端到端任务
  - `dataloader/`: 数据加载器配置
  - `e2e/`: 配置本次训练的多个任务（每个训练配置一个目录，包含 model.py 和 entry.py）
- `project/mmdet3d_plugin/`: 核心代码实现
  - `dataset/`: 数据集和数据加载器（包含 `e2e_dataset.py` 和 `e2e_data_sample.py`）
  - `engine/`: 训练引擎（dataloader、runner、hooks、loops）
  - `models/`: 模型实现（backbones、necks、dense_heads、layers、detectors）
    - `backbones/`: ResNet, BEVFormerEncoder, PVEncoder, VoxelNet, HNet, EfficientNetV2
    - `necks/`: FPN, BiFPN
    - `dense_heads/`: MotionHead, MapHead, PNCHead, SimulationScoreHead, OccHead, Cyc2DHead, LiDARLandHead
  - `loss/`: 损失函数实现
- `test/`: 测试代码

## 配置目录说明

| 目录 | 说明 |
|------|------|
| `feat/` | 特征生成相关配置，包含 common（Image Backbone）、bev（BEV 特征提取）、pv（PV 特征提取）、lidar（LiDAR 特征提取） |
| `head/` | 各种任务头配置，包含 bev、pv、lidar、map、pnc 等不同类型的任务头 |
| `task/` | 将各种任务头组成一个端到端任务，每个任务配置包含特征提取器和多个任务头的组合 |
| `e2e/` | 配置本次训练的多个任务，每个训练配置目录包含 model.py（模型配置）和 entry.py（训练入口配置）。**注意：原根目录 `configs/model.py` 已删除，所有模型配置统一放在 `e2e/` 对应训练目录下。** |

## 开发工作流

### 添加新功能时
1. 检查 `project/mmdet3d_plugin/models/`、`project/mmdet3d_plugin/dataset/`、`project/mmdet3d_plugin/engine/` 中的现有组件
2. 通过 `project/mmdet3d_plugin/registry.py` 注册新组件
3. 在 `project/configs/` 中创建相应的配置文件
4. 遵循单任务前向传播模式：`E2EBaseModel` 每次只处理一个任务

### 配置文件约定
- 使用 `_base_` 列表进行继承
- 使用 `_delete_=True` 覆盖整个配置段
- `e2e/<训练配置>/model.py` 定义最终模型
- `e2e/<训练配置>/entry.py` 定义训练入口配置（包含多任务 DataLoader 字典）

### 模型实现模式
- `E2EBaseModel` 继承自 `mmengine.model.BaseModel`
- `forward()` 和 `loss()` 接收 `task_name` 参数，只处理指定任务
- 通过 `MODELS.build(cfg)` 构建子组件
- 使用 `@MODELS.register_module()` 装饰器

### 数据集实现模式
- 继承自 `mmengine.dataset.BaseDataset`
- 重写 `load_data_list()`、`parse_data_info()`、`filter_data()` 方法
- 使用 `@DATASETS.register_module()` 装饰器
- `E2EDataSample` 数据结构属于 dataset 功能范围，放在 `dataset/` 目录下

### 钩子实现模式
- 继承自 `mmengine.hooks.Hook`
- 实现相关的阶段方法（before_train_epoch、after_train_iter 等）
- 使用 `@HOOKS.register_module()` 装饰器

### 模块共享机制
- 在 `model.py` 中定义 `shared_modules` 字典
- Task 配置中使用 `dict(type='ModuleName', shared=True, shared_name='module_name')` 引用共享模块
- `E2EBaseModel` 会实例化共享模块并传递给所有 Task

### 多任务训练循环
- 重写 `build_dataloader` 返回 `MultiTaskDataLoader`
- `entry.py` 中 `train_dataloader` 是 `任务名:DataLoader配置` 的字典
- 重写 `EpochBasedTrainLoop.run_epoch` 依次从 `MultiTaskDataLoader` 获取每个任务数据
- 调用 `model.train_step(data, task_name)` 执行单任务前向/反向传播
- 所有任务执行完后统一调用 `optimizer.step()`

## 重要说明
- 所有组件必须在使用前进行注册
- 配置文件是 Python 文件，不是 YAML/JSON
- 训练入口点是使用 `Runner.from_cfg()` 的 `tools/train.py`
- 核心代码实现在 `project/mmdet3d_plugin/` 目录下，遵循 mmdetection3d 的代码组织规范
- `E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在 `run_epoch` 中处理
- 所有类必须添加标准的文档字符串说明
- **模型配置已内聚至 `e2e/<训练配置>/model.py`，不再使用根目录 `configs/model.py`**
- **`E2EDataSample` 属于 dataset 功能范围，放在 `project/mmdet3d_plugin/dataset/` 目录下**
