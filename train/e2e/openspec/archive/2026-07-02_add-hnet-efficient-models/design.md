# Design: 高效模型组件 (EfficientNetV2 + BiFPN)

## EfficientNetV2 设计

### 核心模块

#### MBConv (Mobile Inverted Bottleneck Conv)
```
Input -> Expansion(1x1) -> DWConv(3x3) -> SE -> Projection(1x1) -> +Shortcut -> Output
```
- Expansion: 1x1 卷积扩展通道数
- DWConv: 3x3 深度可分离卷积
- SE: Squeeze-and-Excitation 注意力
- Projection: 1x1 卷积投影回输出通道
- Shortcut: 当 stride=1 且输入输出通道相同时使用

#### FusedMBConv
```
Input -> FusedConv(3x3) -> SE -> Projection(1x1) -> +Shortcut -> Output
```
- 将 Expansion 和 DWConv 融合为普通 3x3 卷积
- 在网络浅层使用，提升训练速度

### 变体配置

| 变体 | 参数量 | Stage 配置 |
|------|--------|-----------|
| b0   | 7M     | 6 stages  |
| s    | 22M    | 6 stages  |
| m    | 54M    | 7 stages  |
| l    | 120M   | 7 stages  |

### Stochastic Depth
- 使用 DropPath 实现随机丢弃整个分支
- 训练时随机丢弃，推理时保留
- 丢弃概率线性衰减

## BiFPN 设计

### 加权特征融合
```
output = (w1 * x1 + w2 * x2 + ...) / (w1 + w2 + ... + ε)
```
- w_i 为可学习权重，通过 ReLU 确保非负
- ε = 0.0001 避免除零

### 双向融合路径

以 5 个输入 (P3-P7) 为例：

**自顶向下路径**:
```
P7_td = P7
P6_td = Fuse(P6, Upsample(P7_td))
P5_td = Fuse(P5, Upsample(P6_td))
P4_td = Fuse(P4, Upsample(P5_td))
P3_td = Fuse(P3, Upsample(P4_td))
```

**自底向上路径**:
```
P3_out = P3_td
P4_out = Fuse(P4_td, Downsample(P3_out))
P5_out = Fuse(P5_td, Downsample(P4_out))
P6_out = Fuse(P6_td, Downsample(P5_out))
P7_out = Fuse(P7_td, Downsample(P6_out))
```

### 多层堆叠
- 默认 3 层 BiFPN 堆叠
- 每层执行完整的双向融合
- 第一层使用输入通道，后续层使用输出通道

## 与现有组件的区别

| 组件 | 类型 | 特点 | 适用场景 |
|------|------|------|---------|
| HNet | Backbone | 纯 CNN，专为征程 6 设计 | 地平线芯片部署 |
| EfficientNetV2 | Backbone | Fused-MBConv，高效训练 | 云端/边缘通用部署 |
| FPN | Neck | 单向融合，简单高效 | 标准目标检测 |
| BiFPN | Neck | 双向融合，加权融合 | 高效多尺度融合 |
