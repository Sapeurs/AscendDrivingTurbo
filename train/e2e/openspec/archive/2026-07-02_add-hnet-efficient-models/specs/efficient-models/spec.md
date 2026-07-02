# Efficient Models Specification

## Requirement: HNet Backbone
框架 MUST 提供 `HNet` (Hybrid Efficient Network) 实现，专为地平线征程 6 系列芯片设计的高效纯 CNN backbone。

#### Scenario: HNet TinyM 变体
- **WHEN** 使用 `HNet(variant='TinyM')`
- **THEN** 框架 MUST 构建包含 4 个 stage 的纯 CNN backbone，通道配置 [64, 128, 192, 384]，使用 GroupDWCB/AltDWCB/DWCB block 和 S2DDown 下采样

#### Scenario: HNet TinyE 变体
- **WHEN** 使用 `HNet(variant='TinyE')`
- **THEN** 框架 MUST 构建包含 4 个 stage 的纯 CNN backbone，通道配置 [48, 96, 192, 384]

#### Scenario: HNet 自定义配置
- **WHEN** 使用 `HNet(custom_config={...})` 提供自定义 depth、block_cls、width 等配置
- **THEN** 框架 MUST 根据自定义配置灵活构建 HNet 网络结构

## Requirement: EfficientNetV2 Backbone
框架 MUST 提供 `EfficientNetV2` 实现，基于 Google 论文 "EfficientNetV2: Smaller Models and Faster Training" (ICML 2021)。

#### Scenario: EfficientNetV2-S 高效特征提取
- **WHEN** 使用 `EfficientNetV2(variant='s')`
- **THEN** 框架 MUST 构建包含 Fused-MBConv 和 MBConv 模块的高效 backbone，22M 参数，使用 Stochastic Depth 正则化

#### Scenario: EfficientNetV2 多尺度输出
- **WHEN** 使用 `EfficientNetV2(variant='s', out_indices=(2, 3, 4, 5))`
- **THEN** 框架 MUST 输出 4 个尺度的特征图，通道数分别为 [64, 128, 160, 256]

## Requirement: BiFPN Neck
框架 MUST 提供 `BiFPN` (Bidirectional Feature Pyramid Network) 实现，支持高效双向多尺度特征融合，基于论文 "EfficientDet: Scalable and Efficient Object Detection" (CVPR 2020)。

#### Scenario: 双向特征融合
- **WHEN** 输入多尺度特征列表 `[P3, P4, P5, P6, P7]`
- **THEN** BiFPN MUST 执行自顶向下路径融合（上采样 + 加权融合）和自底向上路径融合（下采样 + 加权融合）

#### Scenario: 加权特征融合
- **WHEN** BiFPN 节点融合多个输入特征
- **THEN** MUST 使用可学习权重进行加权求和，通过 ReLU 确保权重非负，并使用 ε=0.0001 归一化

#### Scenario: 多层 BiFPN 堆叠
- **WHEN** 配置 `num_bifpn_layers=3`
- **THEN** 框架 MUST 堆叠 3 层 BiFPN，每层执行完整的双向特征融合
