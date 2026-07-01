# E2E 训练框架项目上下文

## 概述
基于 MMEngine 构建的端到端自动驾驶模型训练框架，灵感来源于 UniAD 架构。该框架支持通过配置文件模块化组合不同的感知模态（BEV、PV、LiDAR），并采用多任务独立数据加载器与统一优化器更新的训练范式。不同 Task 之间支持共享底层模块。

## 技术栈
- **框架**: MMEngine 0.11.0rc2
- **参考项目**: mmdetection3d-1.4.0, UniAD
- **语言**: Python 3.8+
- **深度学习**: PyTorch 2.0+

## 架构模式
- **基于注册表的组件注册**: 所有组件通过 MMEngine 注册表进行注册
- **分层配置驱动**: 特征提取(feat) -> 任务头(head) -> 任务组合(task) -> 训练入口配置(entry.py 包含 model.py)
- **模块共享机制**: 不同 Task 可以共享底层模块（如 Image Backbone、BEV Encoder），避免重复计算
- **单任务前向传播**: `E2EBaseModel` 每次 forward/loss 只处理一个任务，多任务调度在 `run_epoch` 中处理
- **三模式前向传播**: 所有模型支持 'tensor'、'predict' 和 'loss' 三种前向模式

## 目录结构
```
e2e/
├── tools/                      # 训练/测试脚本
├── project/
│   ├── configs/                # 配置文件目录
│   │   ├── feat/               # 特征生成相关配置
│   │   ├── head/               # 各种任务头配置
│   │   ├── task/               # Task 级别配置（将各种任务头组成一个端到端任务）
│   │   ├── dataloader/         # 数据加载器配置
│   │   ├── _base_/             # 基础配置
│   │   └── e2e/                # 最终训练总配置（配置本次训练的多个任务）
│   │       └── <训练配置名>/   # 每种训练配置一个目录
│   │           ├── model.py    # 该训练配置下的最终模型配置（替代原根目录 model.py）
│   │           └── entry.py    # 传给 MMEngine 的训练入口配置
│   └── mmdet3d_plugin/         # 核心代码实现
│       ├── dataset/            # 数据集和数据加载器
│       │   ├── e2e_dataset.py
│       │   ├── e2e_data_sample.py  # E2E 数据样本结构
│       │   └── transforms/
│       ├── engine/             # 训练引擎
│       │   ├── dataloader/     # 自定义 DataLoader (MultiTaskDataLoader)
│       │   └── runner/         # 自定义 Runner 和 Loop (重写 run_epoch)
│       ├── models/             # 模型实现
│       │   ├── backbones/      # Backbone 网络（ResNet, BEVFormerEncoder, PVEncoder, VoxelNet, HNet, EfficientNetV2）
│       │   ├── necks/          # Neck 网络（FPN, BiFPN）
│       │   ├── dense_heads/    # 任务头（MotionHead, MapHead, PNCHead, OccHead, Cyc2DHead, LiDARLandHead）
│       │   ├── layers/         # 基础网络层
│       │   └── detectors/      # 检测器/总模型 (E2EBaseModel 单任务前向)
│       └── loss/               # 损失函数实现
└── test/                       # 测试代码
```

## 配置目录说明

| 目录 | 说明 |
|------|------|
| `feat/` | 特征生成相关配置，包含 common（Image Backbone）、bev（BEV 特征提取）、pv（PV 特征提取）、lidar（LiDAR 特征提取） |
| `head/` | 各种任务头配置，包含 bev、pv、lidar、map、pnc 等不同类型的任务头 |
| `task/` | 将各种任务头组成一个端到端任务，每个任务配置包含特征提取器和多个任务头的组合 |
| `e2e/` | 配置本次训练的多个任务，每个训练配置目录包含 model.py（模型配置）和 entry.py（训练入口配置） |

## 编码规范
- 遵循 MMEngine 和 mmdetection3d 的组件设计规范
- 所有函数签名使用类型注解
- 所有组件通过自定义注册表进行注册
- 配置文件使用 Python 格式，支持 `_base_` 继承
- 所有类必须添加标准的文档字符串说明

## 测试策略
- 针对各个组件的单元测试（放在 `test/` 目录）
- 针对多 Task 训练循环的集成测试
- 配置验证测试
