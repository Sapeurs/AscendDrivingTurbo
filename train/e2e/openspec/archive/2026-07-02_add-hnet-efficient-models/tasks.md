# Tasks: 高效模型组件 (EfficientNetV2 + BiFPN)

## 1. EfficientNetV2 Backbone 实现
- [x] 创建 `project/mmdet3d_plugin/models/backbones/efficientnetv2.py`
- [x] 实现 MBConv 模块（Mobile Inverted Bottleneck Conv）
- [x] 实现 FusedMBConv 模块（融合版，加速浅层计算）
- [x] 实现 SEBlock 注意力机制（Squeeze-and-Excitation）
- [x] 实现 DropPath / Stochastic Depth 正则化
- [x] 实现预定义变体配置 (b0, s, m, l)
- [x] 支持多尺度特征输出 (out_indices 配置)
- [x] 支持阶段冻结 (frozen_stages 配置)

## 2. BiFPN Neck 实现
- [x] 创建 `project/mmdet3d_plugin/models/necks/bifpn.py`
- [x] 实现 BIFPNNode 加权融合节点
- [x] 实现 BiFPNLayer 单层双向特征融合
- [x] 实现 BiFPN 多层堆叠
- [x] 支持可学习权重融合（快速归一化）
- [x] 支持自定义层级数量和重复次数

## 3. 模块注册与导出
- [x] 更新 `project/mmdet3d_plugin/models/backbones/__init__.py` 导出 EfficientNetV2
- [x] 更新 `project/mmdet3d_plugin/models/necks/__init__.py` 导出 BiFPN
- [x] 更新 `project/mmdet3d_plugin/models/__init__.py` 统一导出

## 4. OpenSpec 更新
- [x] 更新 `openspec/specs/e2e-training-framework/spec.md` 添加 EfficientNetV2 和 BiFPN 规格
- [x] 更新 `openspec/project.md` 更新目录结构说明
- [x] 更新 `openspec/AGENTS.md` 更新组件列表

## 5. 文档
- [x] 为 EfficientNetV2 添加完整文档字符串
- [x] 为 BiFPN 添加完整文档字符串
- [x] 添加使用示例和配置说明
