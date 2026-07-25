# E2E 训练框架

基于 MMEngine 构建的端到端自动驾驶模型训练框架，支持通过配置文件模块化组合 BEV、PV 和 LiDAR 任务。采用分层配置架构与多任务独立数据流训练范式，支持不同 Task 之间共享底层模块。`E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在 `run_epoch` 中处理。

## 功能特性

- **分层配置系统**: feat(特征生成) -> head(任务头) -> task(任务组合) -> e2e/<训练配置>/(model.py + entry.py)
- **多任务独立数据流**: 每个 Task 拥有独立的 DataLoader，训练时轮流执行前向/反向传播，最后统一更新优化器
- **模块共享机制**: 不同 Task 可以共享底层模块（如 Image Backbone、BEV Encoder），避免重复计算
- **单任务前向传播**: `E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在 `run_epoch` 中处理
- **基于注册表的组件**: 所有模型、数据集、钩子和变换通过兼容 MMEngine 的注册表进行注册
- **可扩展的钩子**: 用于可视化、梯度监控、权重迁移和内存检查的自定义钩子
- **MMEngine 集成**: 使用 `Runner.from_cfg()` 进行标准训练，支持自定义 Runner

## 目录结构

```
e2e/
├── tools/                          # 训练/测试脚本
│   ├── train.py                    # 入口脚本
│   ├── dist_train.sh               # 多节点训练脚本
│   └── slurm_train.sh              # Slurm 训练脚本
├── project/
│   ├── configs/                    # 配置文件目录
│   │   ├── feat/                   # 特征生成相关配置
│   │   │   ├── common/             # Image Backbone 配置 (resnet50.py)
│   │   │   ├── bev/                # BEV 特征提取配置 (bevformer_encoder.py)
│   │   │   ├── pv/                 # PV 特征提取配置 (pv_encoder.py)
│   │   │   └── lidar/              # LiDAR 特征提取配置 (lidar_encoder.py)
│   │   ├── head/                   # 各种任务头配置
│   │   │   ├── bev/                # BEV Head (mo_head, map_head, pnc_head, simulation_score_head, occ_head)
│   │   │   ├── pv/                 # PV Head (cyc2d_head)
│   │   │   ├── lidar/              # LiDAR Head (lidar_land_head)
│   │   │   ├── map/                # 地图头配置
│   │   │   └── pnc/                # 规控头配置
│   │   ├── task/                   # Task 级别配置（将各种任务头组成一个端到端任务）
│   │   │   ├── bev/                # BEV Task (mo_task, occ_task)
│   │   │   ├── pv/                 # PV Task
│   │   │   └── lidar/              # LiDAR Task
│   │   ├── dataloader/             # 数据加载器配置
│   │   ├── _base_/                 # 基础配置
│   │   └── e2e/                    # 最终训练总配置（配置本次训练的多个任务）
│   │       └── mo_occ_train/       # 每种训练配置一个目录
│   │           ├── model.py        # 该训练配置下的最终模型配置（替代原根目录 model.py）
│   │           └── entry.py        # 传给 MMEngine 的训练入口配置
│   └── mmdet3d_plugin/             # 核心代码实现
│       ├── dataset/                # 数据集和数据加载器
│       │   ├── e2e_dataset.py
│       │   ├── e2e_data_sample.py  # E2E 数据样本结构
│       │   └── transforms/
│       ├── engine/                 # 训练引擎
│       │   ├── dataloader/         # 自定义 DataLoader (MultiTaskDataLoader)
│       │   ├── runner/             # 自定义 Runner 和 Loop
│       │   ├── hooks/              # 自定义钩子
│       │   └── loops/              # 多 DataLoader 训练循环 (重写 run_epoch)
│       ├── models/                 # 模型实现
│       │   ├── backbones/          # Backbone 网络
│       │   ├── necks/              # Neck 网络
│       │   ├── dense_heads/        # 任务头
│       │   ├── layers/             # 基础网络层
│       │   ├── detectors/          # 检测器/总模型 (E2EBaseModel 单任务前向)
│       │   └── data_preprocessor.py
│       └── loss/                   # 损失函数实现
└── test/                           # 测试代码
```

## 配置目录说明

| 目录 | 说明 |
|------|------|
| `feat/` | **特征生成相关配置**。包含不同模态的特征提取器配置，如 common（Image Backbone）、bev（BEV 特征提取）、pv（PV 特征提取）、lidar（LiDAR 特征提取）。用于定义模型如何从原始传感器数据中提取特征。 |
| `head/` | **各种任务头配置**。包含不同类型的任务头配置，如 bev、pv、lidar、map、pnc 等。每个任务头负责特定的预测任务（如运动预测、地图分割、占据预测、规控等）。 |
| `task/` | **将各种任务头组成一个端到端任务**。每个 Task 配置将特定的特征提取器和多个任务头组合成一个完整的端到端任务。例如 `mo_task` 组合了 image_backbone + bev_encoder + mo_head + map_head + pnc_head + simulation_score_head。 |
| `e2e/` | **配置本次训练的多个任务**。每个训练配置目录包含 `model.py`（定义要训练的模型和任务组合）和 `entry.py`（定义训练入口配置，包括多任务 DataLoader 字典、优化器、学习率调度器等）。**原根目录 `configs/model.py` 已删除，所有模型配置内聚于此。** |

## 安装

```bash
pip install mmengine torch torchvision
```

## 使用方法

### 基础训练

```bash
python tools/train.py project/configs/e2e/mo_occ_train/entry.py --work-dir ./work_dirs/e2e_model
```

### 恢复训练

```bash
python tools/train.py project/configs/e2e/mo_occ_train/entry.py --work-dir ./work_dirs/e2e_model --resume
```

### 分布式训练 (多节点)

```bash
bash tools/dist_train.sh project/configs/e2e/mo_occ_train/entry.py 4
```

### Slurm 集群训练

```bash
bash tools/slurm_train.sh <partition> <job_name> project/configs/e2e/mo_occ_train/entry.py <gpus>
```

### 配置覆盖

```bash
python tools/train.py project/configs/e2e/mo_occ_train/entry.py --cfg-options train_cfg.max_epochs=50 optim_wrapper.optimizer.lr=1e-4
```

## 配置说明

### 分层配置架构

1. **feat/**: 特征生成相关配置
   - `common/`: Image Backbone (如 ResNet50)
   - `bev/`: BEV 特征提取器 (如 BEVFormerEncoder)
   - `pv/`: PV 特征提取器
   - `lidar/`: LiDAR 特征提取器

2. **head/**: 各种任务头配置
   - `bev/`: mo_head, map_head, pnc_head, simulation_score_head, occ_head
   - `pv/`: cyc2d_head
   - `lidar/`: lidar_land_head
   - `map/`: 地图相关任务头
   - `pnc/`: 规控相关任务头

3. **task/**: 将各种任务头组成一个端到端任务
   - 每个 Task 组合特定的特征提取器和任务头
   - 示例: `mo_task` = image_backbone + bev_encoder + mo_head + map_head + pnc_head + simulation_score_head

4. **e2e/<训练配置>/model.py**: 模型配置
   - 组合多个 Task 进行训练
   - 定义共享模块 (shared_modules)
   - **替代了原有的根目录 `configs/model.py`**

5. **e2e/<训练配置>/entry.py**: 训练入口配置
   - 定义多任务 DataLoader 字典 (`train_dataloader = dict(mo_task=..., occ_task=...)`)
   - 定义优化器、学习率调度器等训练超参数

### 模块共享配置

```python
# project/configs/e2e/mo_occ_train/model.py
shared_modules = dict(
    image_backbone=dict(type='ResNet', depth=50, ...),
    bev_encoder=dict(type='BEVFormerEncoder', num_layers=6, ...),
)

model = dict(
    type='E2EBaseModel',
    shared_modules=shared_modules,
    tasks=[
        dict(
            type='MoTask',
            image_backbone=dict(type='ResNet', shared=True, shared_name='image_backbone'),
            bev_encoder=dict(type='BEVFormerEncoder', shared=True, shared_name='bev_encoder'),
            ...
        ),
        ...
    ],
)
```

### 多任务 DataLoader 配置

```python
# project/configs/e2e/mo_occ_train/entry.py
train_dataloader = dict(
    mo_task=dict(
        batch_size=2,
        num_workers=4,
        sampler=dict(type='DefaultSampler', shuffle=True),
        dataset=dict(...),
    ),
    occ_task=dict(
        batch_size=2,
        num_workers=4,
        sampler=dict(type='DefaultSampler', shuffle=True),
        dataset=dict(...),
    ),
)
```

### 配置继承示例

```python
# project/configs/task/bev/mo_task.py
_base_ = [
    '../../feat/common/resnet50.py',
    '../../feat/bev/bevformer_encoder.py',
    '../../head/bev/mo_head.py',
    # ...
]

mo_task = dict(
    type='MoTask',
    image_backbone=_base_[0].image_backbone,
    bev_encoder=_base_[1].bev_encoder,
    heads=dict(
        mo_head=_base_[2].mo_head,
        # ...
    ),
)
```

## 训练循环说明

### MultiTaskDataLoader
- 封装多个任务的独立 DataLoader
- 提供 `get_task_data(task_name)` 接口按任务名获取数据
- 自动处理迭代器重置，支持无限循环采样

### MultiTaskTrainLoop (重写 run_epoch)
```python
def run_epoch(self):
    for idx in range(len(self.dataloader)):
        for task_name in self.task_names:
            task_data = self.dataloader.get_task_data(task_name)
            model.train_step(task_data, optim_wrapper, task_name)
```

### E2EBaseModel (单任务前向)
```python
def loss(self, inputs, data_samples, task_name):
    task_model = self.task_models[task_name]
    return task_model.loss(inputs, data_samples)
```

## 扩展框架

### 添加新的任务头

1. 在 `project/mmdet3d_plugin/models/dense_heads/` 中实现新 Head 类
2. 使用 `@MODELS.register_module()` 注册
3. 在 `project/configs/head/` 下创建对应配置文件
4. 在 Task 配置中引用该 Head

### 添加自定义钩子

1. 创建 `project/mmdet3d_plugin/engine/hooks/my_hook.py`
2. 使用 `@HOOKS.register_module()` 注册
3. 实现相关的阶段方法
4. 在 `entry.py` 的 `custom_hooks` 中添加

### 添加新的训练配置

1. 在 `project/configs/e2e/` 下创建新目录 (如 `my_train/`)
2. 创建 `model.py` 定义模型配置
3. 创建 `entry.py` 定义训练入口配置（多任务 DataLoader 字典）
4. 运行 `python tools/train.py project/configs/e2e/my_train/entry.py`

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- MMEngine 0.11.0+

## 性能优化

### 融合 AdamW 优化器

训练配置中的 AdamW 优化器已启用 `fused=True` 参数，将多个优化器操作（梯度计算、权重衰减、动量更新等）融合到单个 CUDA kernel 中执行，显著降低 kernel launch 开销。

**性能提升:** 在典型配置下可提升训练吞吐量 5-15%

**兼容性:**
- 需要 PyTorch 2.0+ 和 CUDA 环境
- 如果环境不支持 fused 参数，PyTorch 会自动降级到标准实现

**配置示例:**
```python
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01, fused=True),
)
```

## 许可证

MIT License
