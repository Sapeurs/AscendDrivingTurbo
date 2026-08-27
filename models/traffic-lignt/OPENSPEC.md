# Traffic Light Detection Model — Open Specification

> **版本**: 1.0  
> **日期**: 2026-08-08  
> **基于**: PerceptionOneModelV2 FVP 模式 (`tstl_model_structure_report.md`)  
> **框架**: PyTorch (>= 2.0)  
> **硬件**: CPU / GPU / Huawei Ascend NPU

---

## 1. 概述

本规范定义了一个基于 **Sparse4D KeyPoints** 范式的红绿灯检测模型。该模型从前视三目相机图像中提取特征，通过稀疏查询机制在 3D 空间中定位并识别红绿灯，支持灯型分类、颜色识别、闪烁状态检测和倒计时数字识别。

### 1.1 核心设计原则

- **稀疏查询**: 使用固定数量 (32) 的可学习查询点，每个查询点由空间位置 (anchor) 和语义特征 (feature) 双通道表示
- **多帧时序**: 通过 QIM (Query Interaction Module) 跨帧传递检测结果，提升跟踪稳定性
- **多目融合**: 3 路前视相机 (110°/60°/30°) 通过 Deformable Attention 加权融合
- **深层监督**: 4 层解码器每层输出预测，训练时全部参与 loss 计算

### 1.2 模型能力

| 能力 | 说明 |
|------|------|
| 3D 定位 | 预测红绿灯在自车坐标系下的 (x, y, z) 位置 |
| 灯型分类 | 17 类 (圆形、箭头、自行车、行人等) |
| 颜色识别 | 5 类 (红、黄、绿、黑、未知) |
| 闪烁状态 | 2 类 (闪烁/不闪烁) |
| 倒计时识别 | 十位 (0-9) + 个位 (0-9) + 存在性 (2类) |
| 灯板级属性 | 通过 SparseTLHead 子模块提供更精细的属性识别 |

---

## 2. 模型架构

### 2.1 整体流程

```
输入图像 [B, 3, 3, 512, 1024]
    │
    ▼
┌─────────────────────────┐
│   HENet Backbone        │  提取多尺度图像特征
│   [B*3, 3, 512, 1024]   │
│   → 4个stage输出         │
└────────────┬────────────┘
             │ 取 stage 0,1,2
             ▼
┌─────────────────────────┐
│   FPN_LSS Neck          │  多尺度特征融合
│   → [B*3, 512, 128, 256]│
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Dim Reduce            │  维度压缩
│   Conv1x1: 512→128      │
│   → [B, 3, 128, 128, 256]│
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   Sparse4DKeyPointsHead │  稀疏查询解码
│   32 queries × 4 layers │
│   → 4组预测输出          │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│   SparseTLHead          │  灯板级属性识别
│   3层decoder + 7个task   │
└─────────────────────────┘
```

### 2.2 HENet Backbone

轻量级 CNN 骨干网络，由 4 个 stage 组成，每个 stage 使用不同类型的卷积 block。

**配置**:
```python
block_nums   = [4, 3, 8, 6]
embed_dims   = [64, 128, 192, 384]
block_cls    = ["GroupDWCB", "GroupDWCB", "AltDWCB", "DWCB"]
mlp_ratios   = [2, 2, 2, 3]
```

**Block 类型**:

| Block | 结构 | 说明 |
|-------|------|------|
| `DWCB` | DWConv(k=3) → PWConv → Act → PWConv → LayerScale + Residual | 深度可分离卷积块 |
| `GroupDWCB` | 同 DWCB，但 PWConv 使用分组卷积 (group_width=64) | 分组深度可分离卷积 |
| `AltDWCB` | 交替使用 (1,5) 和 (5,1) 的 DWConv | 大感受野交替卷积 |
| `S2DDown` | Conv2d(in, out, k=2, s=2) | 空间下采样 (分辨率减半) |

**Shape 流**:
```
[B*3, 3, 512, 1024]
  → Stem: Conv(3→32,s=2) + Conv(32→64,s=2)     → [B*3, 64, 128, 256]
  → Stage 0: GroupDWCB ×4                       → [B*3, 64, 128, 256]   ★ out[0]
  → S2DDown(64→128)                              → [B*3, 128, 64, 128]
  → Stage 1: GroupDWCB ×3                       → [B*3, 128, 64, 128]   ★ out[1]
  → S2DDown(128→192)                             → [B*3, 192, 32, 64]
  → Stage 2: AltDWCB ×8                          → [B*3, 192, 32, 64]    ★ out[2]
  → S2DDown(192→384)                             → [B*3, 384, 16, 32]
  → Stage 3: DWCB ×6                             → [B*3, 384, 16, 32]    ★ out[3]
```

### 2.3 FPN_LSS Neck

多尺度特征融合颈部，将 Backbone 的 3 个 stage 特征对齐到统一分辨率后融合。

**配置**: `in_channels=384 (64+128+192), out_channels=512, scale_factor=2`

**Shape 流**:
```
输入: stage0=[B*3,64,128,256], stage1=[B*3,128,64,128], stage2=[B*3,192,32,64]

对齐到 stage1 分辨率 (64×128):
  x3 = interpolate(stage0, scale=0.5)  → [B*3, 64, 64, 128]
  x2 = stage1                          → [B*3, 128, 64, 128]
  x1 = interpolate(stage2, scale=2)    → [B*3, 192, 64, 128]
  concat                               → [B*3, 384, 64, 128]

DSConv(384→1024) + DSConv(1024→1024)   → [B*3, 1024, 64, 128]
Upsample(×2)                           → [B*3, 1024, 128, 256]
DSConv(1024→512) + Conv1x1(512→512)    → [B*3, 512, 128, 256]
```

### 2.4 Dimension Reduce

```
Conv2d(512→128, k=1) + BN + ReLU
[B, 3, 512, 128, 256] → [B, 3, 128, 128, 256]
```

### 2.5 Sparse4DKeyPointsHead

核心检测头，使用稀疏查询进行 3D 目标检测。

#### 2.5.1 Instance Bank (查询初始化)

```python
num_anchor = 32
det_anchor:  [B, 32, 3]    # 3D空间坐标, kmeans聚类初始化
det_feature: [B, 32, 128]  # 可学习语义嵌入, nn.Parameter
```

- **det_anchor**: 从训练集聚类的 32 个 3D 位置先验，固定不更新
- **det_feature**: `nn.Parameter`，训练中优化为"如何查找红绿灯"的查询模板

#### 2.5.2 Anchor Encoder (Sparse4d3DKeyPointsEncoder)

将 3D 空间坐标编码为 128 维位置嵌入:
```
pos_fc:    Linear(3→128) → ReLU → LayerNorm × 4 循环
output_fc: Linear(128→128) → ReLU → LayerNorm × 4 循环
输出: anchor_embed [B, N, 128]
```

#### 2.5.3 DeformableFeatureAggregation (可变形特征聚合)

将 3D anchor 投影到图像上采样特征，通过注意力加权融合多路相机信息:

```
输入:
  instance_feature: [B, N, 128]
  anchor: [B, N, 3]
  anchor_embed: [B, N, 128]
  feature_maps: [B*3, 128, 128, 256]
  projection_mat: [B, 3, 3, 4]

Step 1 — 3D 关键点生成:
  kps_generator: anchor + feature → key_points [B, N, 1, 3]

Step 2 — 3D→2D 投影:
  pts_2d = proj_mat @ key_points_h → [B, 3, N, 1, 2]
  归一化到 [-1, 1]

Step 3 — Camera Encoder:
  camera_embed = Linear(12→128)(proj_mat[:,:3].flatten) → [B, 3, 128]

Step 4 — 注意力权重:
  feature = instance_feature + anchor_embed → [B, N, 128]
  feat_cam = feature[:,:,None] + camera_embed[:,None] → [B, N, 3, 128]
  weights = Linear(128→8)(feat_cam) → softmax → [B, N, 3, 1, 1, 8]

Step 5 — Grid Sample:
  sampled = grid_sample(feature_maps, pts_2d) → [B, 3, 8, 16, 1, N]

Step 6 — 加权融合:
  fused = (sampled × weights).sum(cam, pts) → [B, N, 128]

Step 7 — 输出投影 + 残差拼接:
  output = cat([Linear(128→128)(fused), instance_feature], dim=-1)
         → [B, N, 256]
```

#### 2.5.4 GNN (MultiheadAttention, Decouple Attention)

```
输入:
  query (det_feature): [B, N, 128]
  key   (同 query 或 track_feature): [B, N, 128]
  query_pos (anchor_embed): [B, N, 128]

Q = cat([query, query_pos], dim=-1)    → [B, N, 256]
K = cat([key, key_pos], dim=-1)        → [B, N, 256]
V = Linear(128→256)(value)             → [B, N, 256]

attn_out = MultiheadAttention(Q, K, V, heads=8, head_dim=32) → [B, N, 256]
output = Linear(256→128)(attn_out) + query  (残差) → [B, N, 128]
```

- **GNN (自注意力)**: query = key = value = det_feature
- **temp_GNN (时序交叉注意力)**: query = det_feature, key/value = track_feature

#### 2.5.5 AsymmetricFFN

```
输入: [B, N, 256]  (来自 deformable 的 cat 输出)
pre_norm: LayerNorm(256)
FC1: Linear(256→512) + ReLU + Dropout(0.1)
FC2: Linear(512→128) + Dropout(0.1)
identity_fc: Linear(256→128)  # 跳跃连接维度对齐
output = identity_fc(input) + FC2(FC1(pre_norm(input))) → [B, N, 128]
```

#### 2.5.6 Refinement Module (Sparse4d3DKeyPointsRefinementModule)

每层解码器的输出预测头:

```
输入: instance_feature [B, N, 128], anchor [B, N, 3], anchor_embed [B, N, 128]

# 回归分支 (3D位置偏移)
feat = instance_feature + anchor_embed
offset = Linear→ReLU→LN→Linear→ReLU→LN→Linear(128→3) + Scale
new_anchor = anchor + offset                          → [B, N, 3]

# 分类分支 (17类灯型)
cls = Linear→ReLU→LN→Linear(128→17)                   → [B, N, 17]

# 颜色分支 (5类)
color = Linear→ReLU→LN→Linear(128→5)                  → [B, N, 5]

# 闪烁分支 (2类)
blink = Linear→ReLU→LN→Linear(128→2)                  → [B, N, 2]

# 倒计时状态 (2类)
countdown_status = Linear→ReLU→LN→Linear(128→2)       → [B, N, 2]

# 倒计时个位 (10类)
countdown_ones = Linear→ReLU→LN→Linear(128→10)        → [B, N, 10]

# 倒计时十位 (10类)
countdown_tens = Linear→ReLU→LN→Linear(128→10)        → [B, N, 10]
```

#### 2.5.7 KeyPointsDecoder (4层解码)

```
操作序列 (共 20 个操作):

Layer 0 (单帧解码器):
  [0] deformable   ← 从图像特征采样
  [1] norm         ← LayerNorm(256)
  [2] ffn          ← AsymmetricFFN
  [3] norm         ← LayerNorm(128)
  [4] refine       ← 预测 anchor偏移 + cls + attr

  ── concat track queries: [B,64,128] ──

Layer 1~3 (时序解码器, ×3):
  [n+0] temp_gnn   ← 时序交叉注意力 (det ← track)
  [n+1] gnn        ← 自注意力
  [n+2] norm       ← LayerNorm(128)
  [n+3] deformable ← 从图像特征采样
  [n+4] ffn        ← AsymmetricFFN
  [n+5] norm       ← LayerNorm(128)
  [n+6] refine     ← 预测

输出: 4组预测 (prediction, cls, color, blink, countdown_*)
```

#### 2.5.8 Query Interaction Module (QIM)

管理时序跟踪，将当前帧的 top-K 检测结果缓存为下一帧的 track queries:

```
当前帧 det: [B, 32, 128] + [B, 32, 3]
  → 按 cls score 排序 → 取 top-32
  → 缓存为 track_feature, track_anchor

下一帧:
  track_feature: [B, 32, 128]   (上帧语义先验)
  track_anchor:  [B, 32, 3]     (上帧位置先验)
```

### 2.6 SparseTLHead (灯板级属性子头)

在检测头输出的 query 基础上，进一步识别灯板级别属性:

```
输入: decoder 输出的 query features [B, 32, 128]

3层 SparseTLDecoder:
  每层: Self-Attention → FFN → LayerNorm

7个 Task Heads:
  color:            Linear(128→4)          # 4类颜色
  blink:            Linear(128→2)          # 2类闪烁
  countdown_tens:   Linear(128→10)         # 十位数字
  countdown_ones:   Linear(128→10)         # 个位数字
  status:           MLP(128→64→64→2)       # 有/无灯
  countdown_status: MLP(128→64→64→2)       # 有/无倒计时
  stoppoint:        MultiBinCls+Reg(9bins) # 停车线位置
```

---

## 3. 数据规范

### 3.1 输入数据

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `imgs` | `[B, 3, 3, 512, 1024]` | float32 | 3路前视相机 RGB (归一化到 [0,1]) |
| `projection_mat` | `[B, 3, 3, 4]` | float32 | 3路相机的 3×4 投影矩阵 |
| `time_interval` | `[B]` | float32 | 帧间时间间隔 (秒) |

**相机说明**:
- Cam 0: H110 (110° 广角), 焦距 ~350px
- Cam 1: H60 (60° 中焦), 焦距 ~700px
- Cam 2: H30 (30° 长焦), 焦距 ~1400px

### 3.2 Ground Truth 标注

每个样本包含 1~N_gt 个红绿灯标注 (N_gt 可变):

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `gt_positions` | `[N_gt, 3]` | float32 | 3D 位置 (x, y, z) 自车坐标系 |
| `gt_cls` | `[N_gt]` | int64 | 灯型类别 (0~16, 见 §4.1) |
| `gt_color` | `[N_gt]` | int64 | 颜色 (0~4, 见 §4.2) |
| `gt_blink` | `[N_gt]` | int64 | 闪烁状态 (0~1) |
| `gt_countdown_status` | `[N_gt]` | int64 | 倒计时存在 (0=无, 1=有) |
| `gt_countdown_ones` | `[N_gt]` | int64 | 倒计时个位 (0~9) |
| `gt_countdown_tens` | `[N_gt]` | int64 | 倒计时十位 (0~9) |

### 3.3 推理输出

```python
# results: List[Dict], len = batch_size
results[i] = {
    "positions": Tensor[K, 3],         # 检测到的 K 个红绿灯 3D 坐标
    "scores": Tensor[K],               # 置信度 (cls_score 最大值)
    "classes": Tensor[K],              # 灯型类别 (0~16)
    "colors": Tensor[K],               # 颜色 (0~4)
    "blinks": Tensor[K],               # 闪烁状态 (0~1)
    "countdown_status": Tensor[K],     # 倒计时存在 (0~1)
    "countdown_ones": Tensor[K],       # 倒计时个位 (0~9)
    "countdown_tens": Tensor[K],       # 倒计时十位 (0~9)
}
```

**后处理**: 仅使用最后一层 (Layer 3) 的预测，过滤 `score > 0.1` 的结果。

---

## 4. 标签体系

### 4.1 灯型分类 (17类)

| ID | 名称 | 说明 |
|----|------|------|
| 0 | ROUND | 圆形灯 |
| 1 | ARROW_UP | 直行箭头 |
| 2 | ARROW_LEFT | 左转箭头 |
| 3 | ARROW_RIGHT | 右转箭头 |
| 4 | ARROW_U_TURN | 掉头箭头 |
| 5 | COUNTDOWN | 倒计时灯 |
| 6 | ARROW_DOWN | 向下箭头 |
| 7 | ARROW_U_TURN_LEFT | 左掉头箭头 |
| 8 | ARROW_UP_LEFT | 直行左转箭头 |
| 9 | ARROW_UP_RIGHT | 直行右转箭头 |
| 10 | BICYCLE | 自行车灯 |
| 11 | PEDESTRIAN | 行人灯 |
| 12 | CROSS | 叉形灯 |
| 13 | ARROW_OTHERS | 其他箭头 |
| 14 | SHAPE_UNKNOWN | 形状未知 |
| 15 | CHINESE | 中文灯 |
| 16 | SHAPE_OTHER | 其他形状 |

### 4.2 颜色分类 (5类)

| ID | 名称 |
|----|------|
| 0 | RED |
| 1 | YELLOW |
| 2 | GREEN |
| 3 | BLACK |
| 4 | UNKNOWN |

### 4.3 闪烁状态 (2类)

| ID | 名称 |
|----|------|
| 0 | FALSE (不闪烁) |
| 1 | TRUE (闪烁) |

### 4.4 倒计时数字 (10类)

个位和十位分别独立分类，每类 10 个取值 (0~9)。

---

## 5. 训练规范

### 5.1 损失函数

训练时 4 层解码器的预测全部参与 loss 计算 (Deep Supervision):

| 损失项 | 类型 | 权重 | 预测 | 标签 |
|--------|------|------|------|------|
| `loss_cls` | FocalLoss (γ=2, α=0.25) | 5.0 | `[B,32,17]` | GT cls |
| `loss_color` | FocalLoss | 3.0 | `[B,32,5]` | GT color |
| `loss_blink` | FocalLoss | 3.0 | `[B,32,2]` | GT blink |
| `loss_countdown_status` | FocalLoss | 3.0 | `[B,32,2]` | GT countdown_status |
| `loss_countdown_ones` | FocalLoss | 3.0 | `[B,32,10]` | GT countdown_ones |
| `loss_countdown_tens` | FocalLoss | 3.0 | `[B,32,10]` | GT countdown_tens |
| `loss_points` | L1Loss | 0.25 | `[B,32,3]` | GT positions |
| `loss_tl_color_*` | FocalLoss | 1.0 | SparseTLHead color | GT color |
| `loss_tl_blink_*` | FocalLoss | 1.0 | SparseTLHead blink | GT blink |
| `loss_tl_status_*` | FocalLoss | 1.0 | SparseTLHead status | GT status |
| `loss_tl_countdown_*` | FocalLoss | 1.0 | SparseTLHead countdown | GT countdown |
| `loss_tl_stoppoint_*` | FocalLoss+L1 | 1.0 | SparseTLHead stoppoint | GT stoppoint |

**总 Loss**: `L = Σ (weight_i × loss_i)` 对 4 层解码器输出求和。

**GT 匹配**: 使用匈牙利匹配 (Hungarian Matching) 将 32 个预测与 N_gt 个 GT 配对，未匹配的预测视为背景 (cls=17, 所有属性 loss 权重为 0)。

### 5.2 优化器

| 参数 | 值 |
|------|-----|
| 优化器 | AdamW |
| 学习率 | 5e-5 |
| weight_decay | 0.01 |
| betas | (0.9, 0.999) |
| lr_scheduler | CosineAnnealing (warmup 500 iters) |
| grad_clip | max_norm=5.0 |

### 5.3 训练流程

```
for epoch in range(max_epochs=5):
    for batch in dataloader:
        # Forward
        outputs = model(imgs, projection_mat, time_interval)

        # Loss
        losses = loss_fn(outputs, gt_targets)
        total_loss = sum(weight_i * loss_i)

        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        lr_scheduler.step()
```

### 5.4 时序训练

- 训练时按连续帧组织数据 (同一场景的连续 N 帧)
- 第 1 帧: track queries 全零初始化
- 第 2~N 帧: track queries 来自上一帧的 QIM 缓存
- 时序信息通过 `time_interval` 编码: `Linear(1→128) → expand → cat → Linear(256→128)`

---

## 6. 推理规范

### 6.1 推理模式

```python
model.eval()
with torch.no_grad():
    results = model.inference(
        imgs=imgs,                           # [B, 3, 3, 512, 1024]
        projection_mat=projection_mat,       # [B, 3, 3, 4]
        time_interval=time_interval,         # [B]
    )
```

### 6.2 推理流程

```
1. 图像特征提取: HENet → FPN_LSS → Dim Reduce
2. 查询初始化: Instance Bank (kmeans anchors + learned features)
3. QIM 获取时序先验 (首帧全零)
4. 4层解码器前向传播
5. 取 Layer 3 输出
6. 后处理:
   - score = softmax(cls_logits).max(dim=-1)
   - mask = score > score_threshold (0.1)
   - 过滤: positions[mask], classes[mask], colors[mask], ...
7. 缓存当前帧结果到 QIM (供下一帧使用)
8. 返回 List[Dict]
```

### 6.3 多帧推理状态管理

```
帧 1: track = zeros → 4层解码 → 输出 → 缓存到 QIM
帧 2: track = 帧1结果 → 4层解码 → 输出 → 更新 QIM
帧 N: track = 帧N-1结果 → 4层解码 → 输出 → 更新 QIM
```

QIM 在推理时通过 `model.update_tracking()` 手动管理。

---

## 7. 部署约束

### 7.1 Ascend NPU 兼容性

- 避免使用 NPU 不支持的算子 (如 `torch.unique`, 部分 `scatter` 操作)
- `grid_sample` 需确认 NPU 支持情况，必要时替换为 `bilinear interpolation`
- BN 使用 `SyncBN` 以支持分布式训练
- 优先使用 `torch_npu` 提供的 NPU 加速算子

### 7.2 性能目标

| 指标 | 目标值 | 说明 |
|------|--------|------|
| 模型参数量 | ~16M | 与原始模型一致 |
| 单帧推理延迟 | < 50ms | Ascend 910, batch=1 |
| 显存占用 | < 4GB | 训练时, batch=1 |

### 7.3 导出格式

- PyTorch: `model.state_dict()` + `torch.jit.trace`
- ONNX: `torch.onnx.export` (需注意 dynamic_axes)
- CANN: 通过 ATC 工具转换为 OM 模型

---

## 8. 文件结构

```
models/traffic-lignt/
├── OPENSPEC.md               ← 本文档
├── README.md                 ← 使用说明
├── requirements.txt          ← Python 依赖
├── configs/
│   └── default.py            ← 超参数配置
├── models/
│   ├── __init__.py
│   ├── backbone.py           ← HENet
│   ├── neck.py               ← FPN_LSS
│   ├── dim_reduce.py         ← 维度压缩
│   ├── instance_bank.py      ← 查询初始化
│   ├── anchor_encoder.py     ← 位置编码
│   ├── deformable.py         ← 可变形特征聚合
│   ├── decoder.py            ← KeyPointsDecoder
│   ├── refine.py             ← 精炼模块
│   ├── qim.py                ← 时序查询管理
│   ├── sparse_tl_head.py     ← 灯板级属性子头
│   ├── loss.py               ← 损失函数
│   └── traffic_light_model.py← 主模型
├── data/
│   ├── __init__.py
│   └── mock_dataset.py       ← Mock 数据加载
├── train.py                  ← 训练脚本
└── inference.py              ← 推理脚本
```

---

## 9. API 接口

### 9.1 模型初始化

```python
from configs.default import get_config
from models.traffic_light_model import TrafficLightModel

cfg = get_config()
model = TrafficLightModel(cfg)
```

### 9.2 训练

```python
# 单步训练
losses = model.forward_train(imgs, projection_mat, time_interval, gt_targets)
total_loss = losses["total_loss"]
total_loss.backward()
```

### 9.3 推理

```python
# 单帧推理
results = model.inference(imgs, projection_mat, time_interval)

# 多帧推理 (需手动管理时序)
model.reset_tracking()  # 重置时序状态
for frame in video:
    results = model.inference(frame.imgs, frame.proj_mat, frame.dt)
```

### 9.4 Mock 数据

```python
from data.mock_dataset import MockTrafficLightDataset, get_mock_dataloader

dataloader = get_mock_dataloader(
    num_samples=100,
    batch_size=1,
    num_cameras=3,
    img_h=512,
    img_w=1024,
)
for batch in dataloader:
    imgs = batch["imgs"]
    proj_mat = batch["projection_mat"]
    gt_targets = batch["gt_targets"]
```

---

*本规范文档基于 PerceptionOneModelV2 FVP 模式的技术报告设计。*
