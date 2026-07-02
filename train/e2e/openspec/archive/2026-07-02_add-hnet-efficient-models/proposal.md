# Proposal: 高效模型组件 (EfficientNetV2 + BiFPN)

## Why
为了提供更多样化的 backbone 和 neck 选择，需要引入 EfficientNetV2 和 BiFPN 这两个高效的模型组件：

1. **EfficientNetV2**: Google 于 2021 年提出的高效卷积网络，相比 V1 版本在训练速度和参数效率上都有显著提升
   - 引入 Fused-MBConv 模块加速浅层计算
   - 使用更小的 expansion ratio 减少内存访问开销
   - 采用 Stochastic Depth 正则化
   - 支持多种变体 (b0, s, m, l) 适应不同资源约束

2. **BiFPN**: EfficientDet 中提出的双向特征金字塔网络，相比标准 FPN 有更好的特征融合效果
   - 双向特征融合：自顶向下 + 自底向上路径
   - 加权特征融合：学习不同输入特征的权重
   - 快速归一化融合：避免数值不稳定
   - 支持多层堆叠提升融合效果

3. **与现有组件的区别**:
   - HNet: 专为地平线征程 6 芯片设计的纯 CNN 架构
   - EfficientNetV2: 通用高效 backbone，适合云端/边缘部署
   - FPN: 标准单向特征金字塔
   - BiFPN: 双向特征金字塔，融合效果更好

## What
构建两个新的高效模型组件：

1. **EfficientNetV2 Backbone**:
   - 实现 MBConv 和 FusedMBConv 模块
   - 实现 SEBlock 注意力机制
   - 实现 Stochastic Depth (DropPath) 正则化
   - 支持 b0, s, m, l 四种预定义变体
   - 支持多尺度特征输出

2. **BiFPN Neck**:
   - 实现加权特征融合节点
   - 实现双向特征融合路径
   - 支持多层 BiFPN 堆叠
   - 与 EfficientNetV2 和其他 backbone 兼容

## Impact
- 新增 `project/mmdet3d_plugin/models/backbones/efficientnetv2.py`
- 新增 `project/mmdet3d_plugin/models/necks/bifpn.py`
- 更新 `project/mmdet3d_plugin/models/backbones/__init__.py`
- 更新 `project/mmdet3d_plugin/models/necks/__init__.py`
- 更新 `project/mmdet3d_plugin/models/__init__.py`
- 更新 openspec 规格说明
- 对现有组件无影响，是独立的扩展
