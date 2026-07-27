# E2E 训练框架规格说明

## Purpose

端到端自动驾驶模型训练框架基于 MMEngine 构建，支持模块化组合 BEV、PV 和 LiDAR 任务。不同 Task 之间可以共享底层模块（如 Image Backbone、BEV Encoder），通过分层配置目录结构和多任务调度机制，实现高效的端到端模型训练。
## Requirements
### Requirement: 分层配置目录结构
框架 MUST 提供分层配置目录结构，包含 `feat/`（特征生成）、`head/`（任务头）、`task/`（任务组合）、`dataloader/`（数据加载器）和 `e2e/`（最终训练总配置）。`e2e/` 目录下每个训练配置一个子目录，包含 `model.py`（模型配置）和 `entry.py`（训练入口配置）。配置文件 MUST 支持通过 `_base_` 进行继承以及组件的自由组合。**框架 MUST 不再提供根级别的 `configs/model.py`，所有模型配置必须放在 `configs/e2e/<训练配置>/model.py` 中。**

#### Scenario: 组合多模态特征提取配置
- **WHEN** 用户在 `feat/` 目录下创建配置，组合 `common/image_backbone.py`、`bev/bev_encoder.py` 和 `lidar/lidar_backbone.py`
- **THEN** 框架 MUST 正确合并所有特征提取模块配置并构建多模态特征提取网络

#### Scenario: 覆盖特定配置段
- **WHEN** 用户在配置段上设置 `_delete_=True`
- **THEN** 框架 MUST 用新配置替换整个继承段

### Requirement: 特征生成配置 (feat)
`configs/feat/` 目录 MUST 包含 `common/`（Image Backbone）、`bev/`（BEV 特征提取）、`pv/`（PV 特征提取）、`lidar/`（LiDAR 特征提取）子目录，分别管理不同模态的特征提取器配置。该目录专门用于特征生成相关配置。

#### Scenario: 加载 BEV 特征提取配置
- **WHEN** 配置引用 `feat/bev/bevformer_encoder.py`
- **THEN** 框架 MUST 构建包含图像 Backbone 和 BEV 编码器的特征提取模块

### Requirement: 任务头配置 (head)
`configs/head/` 目录 MUST 包含 `bev/`、`pv/`、`lidar/`、`map/`、`pnc/` 子目录，分别管理对应类型的任务头配置。`bev/` 下包含 `mo_head`, `map_head`, `pnc_head`, `simulation_score_head`, `occ_head`；`pv/` 下包含 `cyc2d_head`；`lidar/` 下包含 `lidar_land_head`；`map/` 下包含地图相关任务头配置；`pnc/` 下包含规控相关任务头配置。该目录专门用于各种任务头配置。

#### Scenario: 组合 BEV 多任务头
- **WHEN** Task 配置引用 `head/bev/mo_head.py` 和 `head/bev/map_head.py`
- **THEN** 框架 MUST 构建包含运动预测和地图分割头的 BEV 任务模块

### Requirement: Task 级别配置 (task)
`configs/task/` 目录 MUST 包含 `bev/`、`pv/`、`lidar/` 子目录，每个目录定义完整的 Task 配置。`bev/mo_task.py` 必须由 `image_backbone`、`bev` 特征提取、`mo_head`、`map_head`、`pnc_head`、`simulation_score_head` 组成。`bev/occ_task.py` 必须由 `image_backbone`、`bev` 特征提取、`occ_head` 组成。该目录专门用于将各种任务头组成一个端到端任务。

#### Scenario: 加载 mo_task 配置
- **WHEN** 用户引用 `task/bev/mo_task.py`
- **THEN** 框架 MUST 构建包含指定特征提取器和任务头的完整 Task 模型配置

### Requirement: 最终训练总配置 (e2e)
`configs/e2e/` 目录 MUST 包含多个训练配置子目录，每个子目录代表一种完整的训练配置。每个子目录 MUST 包含 `model.py`（定义最终训练模型）和 `entry.py`（传给 MMEngine 的训练入口配置）。`entry.py` MUST 定义 `train_dataloader` 为 `任务名: DataLoader配置` 的字典格式。该目录专门用于配置本次训练的多个任务。**`model.py` 替代了原有的根目录 `configs/model.py`，实现配置的内聚性。**

#### Scenario: 加载训练入口配置
- **WHEN** 用户运行 `python tools/train.py project/configs/e2e/mo_occ_train/entry.py`
- **THEN** 框架 MUST 加载 `entry.py` 作为 MMEngine Runner 的配置，并引用同目录下的 `model.py` 构建模型

#### Scenario: 多任务 DataLoader 配置
- **WHEN** `entry.py` 定义 `train_dataloader=dict(mo_task=..., occ_task=...)`
- **THEN** 框架 MUST 为每个任务构建独立的 DataLoader 并封装到 `MultiTaskDataLoader` 中

### Requirement: 多任务 DataLoader (MultiTaskDataLoader)
框架 MUST 提供 `MultiTaskDataLoader` 类，封装多个任务的独立 DataLoader。该类 MUST 提供接口按任务名获取数据，支持迭代器管理，自动处理不同任务 DataLoader 的循环采样。

#### Scenario: 构建多任务 DataLoader
- **WHEN** 重写 `build_dataloader` 函数接收到任务名:DataLoader配置 字典
- **THEN** 函数 MUST 返回 `MultiTaskDataLoader` 实例，内部为每个任务构建独立 DataLoader

#### Scenario: 从多任务 DataLoader 获取数据
- **WHEN** 调用 `multi_task_dataloader.get_task_data('mo_task')`
- **THEN** MUST 返回 `mo_task` 对应 DataLoader 的下一个批次数据，自动处理迭代器重置

### Requirement: 重写 EpochBasedTrainLoop.run_epoch
框架 MUST 重写 MMEngine 的 `EpochBasedTrainLoop.run_epoch` 方法，使其支持从 `MultiTaskDataLoader` 依次读取每个任务的数据，并将任务名和数据一起传给 Model 进行训练。所有任务执行完毕后统一进行优化器参数更新。

#### Scenario: 执行多任务训练 epoch
- **WHEN** `run_epoch` 执行一次 epoch
- **THEN** MUST 依次从 `MultiTaskDataLoader` 获取每个任务的数据，调用 `model.train_step(data, task_name)` 执行前向/反向传播，所有任务执行完后调用 `optimizer.step()`

#### Scenario: 独立数据加载器同步
- **WHEN** 不同任务的 DataLoader 批次大小或长度不同
- **THEN** `MultiTaskDataLoader` MUST 正确处理各 DataLoader 的迭代节奏，支持无限循环采样

### Requirement: 单任务前向传播的 E2EBaseModel
`E2EBaseModel` 的 `forward()` 和 `loss()` 方法 MUST 每次只处理一个任务。方法 MUST 接收 `task_name` 参数，仅对该任务对应的 TaskModel 执行前向传播和损失计算。多任务的轮流调度由 `run_epoch` 负责。

#### Scenario: 单任务损失计算
- **WHEN** 调用 `model.loss(inputs, data_samples, task_name='mo_task')`
- **THEN** 模型 MUST 仅对 `mo_task` 执行前向传播并返回该任务的损失字典

#### Scenario: 单任务预测
- **WHEN** 调用 `model.predict(inputs, data_samples, task_name='mo_task')`
- **THEN** 模型 MUST 仅对 `mo_task` 执行前向传播并返回该任务的预测结果

### Requirement: 最高层模型总配置 (model.py)
`configs/e2e/<训练配置>/model.py` MUST 定义 `E2EBaseModel` 实例，支持从 `task/` 目录中自由组合单个或多个 Task 进行训练。配置 MUST 支持定义 Task 之间的共享模块。**该文件替代了原有的 `configs/model.py`，使每种训练配置的模型定义独立且完整。**

#### Scenario: 组合多 Task 训练
- **WHEN** `model.py` 指定 `tasks=[dict(type='MoTask', ...), dict(type='OccTask', ...)]` 并定义共享模块
- **THEN** 框架 MUST 构建包含多个 Task 的 `E2EBaseModel`，共享模块只实例化一次

### Requirement: 多 Task 模块共享机制
`E2EBaseModel` MUST 支持不同 Task 之间共享底层模块（如 Image Backbone、BEV Encoder）。配置 MUST 允许指定哪些模块是共享的，共享模块在多个 Task 间复用，只进行一次前向传播计算。

#### Scenario: 配置共享 Image Backbone
- **WHEN** `model.py` 配置 `shared_modules=dict(image_backbone=...)` 且多个 Task 引用该共享模块
- **THEN** 框架 MUST 只实例化一个 Image Backbone 实例，所有 Task 共享同一实例

#### Scenario: 共享模块前向传播
- **WHEN** 多个 Task 共享同一个 BEV Encoder
- **THEN** 框架 MUST 只执行一次 BEV Encoder 的前向传播，将结果缓存并分发给所有使用该模块的 Task

#### Scenario: 共享模块梯度更新
- **WHEN** 多个 Task 使用共享模块并各自计算损失
- **THEN** 框架 MUST 累积所有 Task 对共享模块的梯度，统一进行一次参数更新

### Requirement: 使用 MMEngine Runner 的训练入口点
`tools/train.py` 入口点 MUST 使用 MMEngine 的 `Runner.from_cfg()` API 进行标准训练，并通过 `RUNNERS.build()` 支持自定义 Runner 以实现扩展训练行为。单节点和多节点训练脚本 MUST 提供分布式启动命令。

#### Scenario: 运行标准训练
- **WHEN** 用户运行 `python tools/train.py project/configs/e2e/mo_occ_train/entry.py --work-dir ./output`
- **THEN** 框架 MUST 加载配置，通过 `Runner.from_cfg()` 构建 Runner，并开始多 Task 训练

#### Scenario: 运行分布式训练
- **WHEN** 用户使用 `bash tools/dist_train.sh project/configs/e2e/mo_occ_train/entry.py 4` 运行训练
- **THEN** 框架 MUST 初始化分布式训练并在进程间进行同步

### Requirement: 支持三模式前向传播的自定义模型
所有模型 MUST 继承自 `mmengine.model.BaseModel` 并实现支持三种模式的 `forward()` 方法：'tensor' 用于原始输出，'predict' 用于推理，'loss' 用于训练。

#### Scenario: 训练模式
- **WHEN** Runner 调用 `model.train_step(data, optim_wrapper)`
- **THEN** 模型 MUST 执行 `forward(..., mode='loss')` 并返回损失字典

#### Scenario: 验证模式
- **WHEN** Runner 调用 `model.val_step(data)`
- **THEN** 模型 MUST 执行 `forward(..., mode='predict')` 并返回预测结果

### Requirement: 自定义训练钩子
框架 MUST 支持自定义钩子，可以在各个训练阶段（epoch 前/后、iter 前/后、验证前/后）拦截训练流程。

#### Scenario: 注册自定义钩子
- **WHEN** 配置包含 `custom_hooks=[dict(type='MyHook', param=value)]`
- **THEN** 钩子 MUST 被注册并在适当的训练阶段执行

### Requirement: 代码组织规范
所有核心代码实现 MUST 放在 `project/mmdet3d_plugin/` 目录下，按功能分为 `dataset/`、`engine/`、`models/`、`loss/` 四个子目录。`models/` 下 MUST 包含 `backbones/`、`necks/`、`dense_heads/`、`layers/`、`detectors/` 子目录。`engine/` 下 MUST 包含 `dataloader/`、`runner/` 子目录。**`E2EDataSample` 数据结构属于 dataset 功能范围，必须放在 `dataset/` 目录下。**

#### Scenario: 查找模型实现
- **WHEN** 开发者需要查找 Backbone 实现
- **THEN** 代码 MUST 位于 `project/mmdet3d_plugin/models/backbones/` 目录下

### Requirement: 标准文档字符串
所有类 MUST 添加标准的文档字符串说明，包含类的功能描述、参数说明、使用示例。

#### Scenario: 查看类文档
- **WHEN** 开发者查看任意类的定义
- **THEN** 该类 MUST 包含完整的 docstring，说明类的功能、参数和使用方法

### Requirement: Backbone 网络实现
框架 MUST 提供完整的 Backbone 网络实现，包括 ResNet、BEVFormerEncoder、PVEncoder、VoxelNet、HNet 和 EfficientNetV2。

#### Scenario: ResNet 多尺度特征提取
- **WHEN** 使用 `ResNet(depth=50, num_stages=4, out_indices=(0,1,2,3))`
- **THEN** 框架 MUST 构建包含 BasicBlock/Bottleneck 残差块的完整 ResNet 网络，输出 4 个尺度的特征图

#### Scenario: BEVFormerEncoder Transformer 编码
- **WHEN** 使用 `BEVFormerEncoder(num_layers=6, embed_dims=256, bev_h=200, bev_w=200)`
- **THEN** 框架 MUST 构建包含 BEV queries、positional embedding、self-attention、cross-attention 和 FFN 的 Transformer 编码器，输出 BEV 特征图

#### Scenario: PVEncoder 残差编码
- **WHEN** 使用 `PVEncoder(in_channels=256, out_channels=256, num_layers=4)`
- **THEN** 框架 MUST 构建包含 ResBlock 结构（Conv+BN+ReLU+Conv+BN + 残差连接）的透视视图编码器

#### Scenario: VoxelNet 体素特征提取
- **WHEN** 使用 `VoxelNet(in_channels=4, out_channels=256)`
- **THEN** 框架 MUST 构建包含 VFE（PointNet 风格 MLP + max pooling）、伪图像散射和 2D backbone 的 LiDAR 特征提取网络

#### Scenario: HNet TinyM 变体
- **WHEN** 使用 `HNet(variant='TinyM')`
- **THEN** 框架 MUST 构建地平线征程 6M 芯片优化的纯 CNN backbone，包含 4 个 stage，通道配置 [64, 128, 192, 384]，使用 GroupDWCB/AltDWCB/DWCB block 和 S2DDown 下采样

#### Scenario: HNet TinyE 变体
- **WHEN** 使用 `HNet(variant='TinyE')`
- **THEN** 框架 MUST 构建地平线征程 6E 芯片优化的纯 CNN backbone，包含 4 个 stage，通道配置 [48, 96, 192, 384]

#### Scenario: HNet 自定义配置
- **WHEN** 使用 `HNet(custom_config={...})` 提供自定义 depth、block_cls、width 等配置
- **THEN** 框架 MUST 根据自定义配置灵活构建 HNet 网络结构

#### Scenario: EfficientNetV2-S 高效特征提取
- **WHEN** 使用 `EfficientNetV2(variant='s')`
- **THEN** 框架 MUST 构建包含 Fused-MBConv 和 MBConv 模块的高效 backbone，22M 参数，使用 Stochastic Depth 正则化

#### Scenario: EfficientNetV2 多尺度输出
- **WHEN** 使用 `EfficientNetV2(variant='s', out_indices=(2, 3, 4, 5))`
- **THEN** 框架 MUST 输出 4 个尺度的特征图，通道数分别为 [64, 128, 160, 256]

### Requirement: 多尺度可变形注意力层
框架 MUST 提供 `MultiScaleDeformableAttention` 层实现，支持多尺度特征图上的可变形注意力机制。

#### Scenario: 多尺度采样与注意力融合
- **WHEN** 调用 `attn(query, reference_points, value, value_spatial_shapes)`
- **THEN** 层 MUST 计算采样偏移、生成注意力权重（softmax）、执行 bilinear grid_sample、按头和尺度进行加权融合，并输出投影后的结果

### Requirement: FPN 特征金字塔网络
框架 MUST 提供 `FPN` 实现，支持多尺度特征融合，基于论文 "Feature Pyramid Networks for Object Detection" (CVPR 2017)。

#### Scenario: 自顶向下特征融合
- **WHEN** 输入多尺度特征列表 `[feat_c2, feat_c3, feat_c4, feat_c5]`
- **THEN** FPN MUST 执行 lateral connections（1x1 卷积统一通道数）、自顶向下插值融合、FPN conv（3x3 卷积消除混叠），并输出指定数量的多尺度特征图

#### Scenario: 额外层级生成
- **WHEN** 配置 `num_outs > num_ins`（例如 num_outs=5, num_ins=4）
- **THEN** FPN MUST 通过 3x3 stride-2 卷积在 P5 基础上生成 P6（而非 max pooling）

### Requirement: BiFPN 双向特征金字塔网络
框架 MUST 提供 `BiFPN` 实现，支持高效双向多尺度特征融合，基于论文 "EfficientDet: Scalable and Efficient Object Detection" (CVPR 2020)。

#### Scenario: 双向特征融合
- **WHEN** 输入多尺度特征列表 `[P3, P4, P5, P6, P7]`
- **THEN** BiFPN MUST 执行自顶向下路径融合（上采样 + 加权融合）和自底向上路径融合（下采样 + 加权融合）

#### Scenario: 加权特征融合
- **WHEN** BiFPN 节点融合多个输入特征
- **THEN** MUST 使用可学习权重进行加权求和，通过 ReLU 确保权重非负，并使用 ε=0.0001 归一化

#### Scenario: 多层 BiFPN 堆叠
- **WHEN** 配置 `num_bifpn_layers=3`
- **THEN** 框架 MUST 堆叠 3 层 BiFPN，每层执行完整的双向特征融合

### Requirement: 任务头损失函数
框架 MUST 为每个任务头实现真实的损失函数，而非占位符。

#### Scenario: MotionHead 多模态轨迹损失
- **WHEN** MotionHead 计算损失
- **THEN** 框架 MUST 计算 SmoothL1 轨迹回归损失 + CrossEntropy 模式分类损失

#### Scenario: MapHead 分割损失
- **WHEN** MapHead 计算损失
- **THEN** 框架 MUST 计算 CrossEntropy 分割损失，支持 ignore_index

#### Scenario: PNCHead 规划损失
- **WHEN** PNCHead 计算损失
- **THEN** 框架 MUST 计算 SmoothL1 规划轨迹回归损失（x, y, yaw）

#### Scenario: SimulationScoreHead 评分损失
- **WHEN** SimulationScoreHead 计算损失
- **THEN** 框架 MUST 计算 MSE 评分回归损失

#### Scenario: OccHead 占据损失
- **WHEN** OccHead 计算损失
- **THEN** 框架 MUST 计算 CrossEntropy + Focal Loss 组合损失

#### Scenario: Cyc2DHead 检测损失
- **WHEN** Cyc2DHead 计算损失
- **THEN** 框架 MUST 计算 Focal Loss 分类损失 + SmoothL1 回归损失

#### Scenario: LiDARLandHead 车道线损失
- **WHEN** LiDARLandHead 计算损失
- **THEN** 框架 MUST 计算 CrossEntropy 分类损失 + SmoothL1 回归损失

### Requirement: 分布式训练启动脚本环境变量配置
启动脚本 MUST 自动设置以下环境变量以提升模型运行时的性能和稳定性：

#### 性能优化环境变量
- `ACLNN_CACHE_LIMIT=100000`：ACLNN 缓存限制
- `ASCEND_ENHANCE_ENABLE=1`：启用昇腾增强功能
- `TASK_QUEUE_ENABLE=2`：启用任务队列
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`：NPU 内存分配配置

#### 稳定性提升环境变量
- `MULTI_STREAM_MEMORY_REUSE=1`：启用多流内存复用
- `HCCL_EXEC_TIMEOUT=7200`：执行超时 7200 秒
- `HCCL_CONNECT_TIMEOUT=7200`：连接超时 7200 秒
- `HCCL_RDMA_TIMEOUT=20`：RDMA 超时 20 秒
- `HCCL_RDMA_RETRY_CNT=7`：RDMA 重试次数 7 次
- `HCCL_RDMA_TC=132`：RDMA TC 配置
- `HCCL_RDMA_SL=4`：RDMA SL 配置
- `HCCL_IF_BASE_PORT=64001`：HCCL 基础端口

#### Scenario: 大规模模型训练
- **WHEN** 执行大规模分布式模型训练
- **THEN** 性能优化环境变量 MUST 提升内存利用效率和算子执行效率

#### Scenario: 长时间训练稳定性
- **WHEN** 训练持续时间较长（超过 2 小时）
- **THEN** 稳定性提升环境变量 MUST 确保通信不会因超时而中断

### Requirement: 数据预处理器
数据预处理器 MUST 处理批处理、归一化以及针对相机图像、点云和其他传感器数据的模态特定预处理。

#### Scenario: 预处理多模态批次
- **WHEN** 批次同时包含图像和点云
- **THEN** 预处理器 MUST 对图像进行归一化并对点云进行体素化/堆叠

