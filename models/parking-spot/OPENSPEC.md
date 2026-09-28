# Parking Spot Detection Model — Open Specification

> **版本**: 1.0  
> **日期**: 2026-09-28  
> **架构**: Image Feature Extraction → BEV → Query-based Detection Decoder (Sparse4D / Deformable DETR 范式)  
> **框架**: PyTorch (>= 2.0)  
> **硬件**: CPU / GPU / Huawei Ascend NPU

---

## 1. 概述

本规范定义了一个基于 **图像特征提取 → BEV → 查询式检测 Decoder** 范式的环视泊车车位检测模型。该模型从 4 路环视鱼眼相机图像中提取特征，通过 BEV 编码器投影到鸟瞰图空间，使用 64 个可学习查询通过 4 层 Decoder 进行迭代 Box Refinement，最终输出车位的角点坐标、类型和占用状态。

### 1.1 核心设计原则

- **稀疏查询**: 使用 64 个可学习查询 (learnable queries)，每个查询由空间锚点 (anchor) 和语义特征 (feature) 双通道表示
- **BEV 表征**: 通过可学习 BEV 查询网格从多视角图像特征中聚合信息，生成统一的鸟瞰图特征
- **迭代精化**: 4 层 Decoder 每层进行 Self-Attention + Cross-Attention + FFN + Box Refinement，逐步优化预测
- **深层监督**: 4 层解码器每层输出预测，训练时全部参与 loss 计算 (auxiliary losses)

### 1.2 模型能力

| 能力 | 说明 |
|------|------|
| 车位角点定位 | 预测 4 个角点的 sigmoid 归一化坐标 (8维) |
| 车位类型分类 | 3 类 (平行 / 垂直 / 倾斜) |
| 占用状态判断 | 2 类 (占用 / 空闲) |
| 模糊状态判断 | 2 类 (清晰 / 模糊) |

### 1.3 输出格式

每层 Decoder 输出以下预测，堆叠后形状为 `[num_layers, B, num_query, dim]`：

| 输出 | Shape | 说明 |
|------|-------|------|
| `cls_logits` | `[4, B, 64, 3]` | 分类 logits (平行/垂直/倾斜) |
| `occ_logits` | `[4, B, 64, 2]` | 占用 logits (占用/空闲) |
| `fuzzy_logits` | `[4, B, 64, 2]` | 模糊 logits (清晰/模糊) |
| `coords` | `[4, B, 64, 8]` | sigmoid 归一化坐标 (4角点×2) |

### 1.3 与 traffic-lignt 的对比

| 维度 | traffic-lignt | parking-spot (本模型) |
|------|---------------|----------------------|
| 输入 | 3 路前视相机 | 4 路环视相机 |
| Backbone | HENet | ResNet34 |
| 空间表征 | 3D KeyPoints | BEV 鸟瞰图 |
| 查询数量 | 32 | 64 |
| 时序建模 | QIM 跨帧跟踪 | 无 (单帧检测) |
| 输出目标 | 3D 位置 + 灯型/颜色/闪烁/倒计时 | BEV 角点 + 类型/占用 |
| Decoder | 4 层 (含时序交叉注意力) | 4 层 (纯空间) |

---

## 2. 模型架构

### 2.1 整体流程

```
输入图像 [B, 4, 3, 480, 640] (4路环视相机: 前/后/左/右)
    │
    ▼
┌─────────────────────────────────┐
│   ResNet34 Backbone             │  提取多尺度图像特征
│   [B*4, 3, 480, 640]            │
│   → 4个stage输出                 │
└────────────┬────────────────────┘
             │ stride 4/8/16/32
             ▼
┌─────────────────────────────────┐
│   FPN Neck                      │  多尺度特征融合
│   → [B*4, 256, H/4, W/4]       │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│   BEV Encoder                   │  可学习BEV查询 + 交叉注意力
│   bev_h=100, bev_w=100          │  从多视角特征聚合到BEV
│   → [B, 10000, 256]             │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│   Instance Bank                 │  64 个可学习查询
│   query: [B, 64, 256]           │  + 64 个锚点
│   anchor: [B, 64, 6]            │  (cx, cy, cz, w, h, yaw)
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│   Detection Decoder (×4层)      │  迭代 Box Refinement
│   每层:                          │
│     [1] Self-Attention          │  查询间交互
│     [2] Cross-Attention         │  查询←BEV特征聚合
│     [3] FFN                     │  特征更新
│     [4] Refinement              │  锚点精化
│   → 4组预测输出                  │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────┐
│   最终预测 (最后一层输出)         │
│   corners: [B, 64, 4, 2]        │  4角点BEV坐标
│   types: [B, 64, 3]             │  车位类型
│   occupied: [B, 64, 2]          │  占用状态
│   scores: [B, 64]               │  置信度
└─────────────────────────────────┘
```

### 2.2 ResNet34 Backbone

轻量级 CNN 骨干网络，使用 BasicBlock (残差块) 提取多尺度特征。

**配置**:
```python
backbone_layers = [3, 4, 6, 3]   # ResNet34
backbone_channels = [64, 128, 256, 512]
```

**Shape 流**:
```
[B*4, 3, 480, 640]
  → Stem: Conv(3→64, k=7, s=2) + BN + ReLU + MaxPool  → [B*4, 64, 120, 160]
  → Stage 1: BasicBlock ×3                             → [B*4, 64, 120, 160]   ★ out[0] stride 4
  → Stage 2: BasicBlock ×4, stride=2                   → [B*4, 128, 60, 80]    ★ out[1] stride 8
  → Stage 3: BasicBlock ×6, stride=2                   → [B*4, 256, 30, 40]    ★ out[2] stride 16
  → Stage 4: BasicBlock ×3, stride=2                   → [B*4, 512, 15, 20]    ★ out[3] stride 32
```

### 2.3 FPN Neck

特征金字塔网络，将多尺度特征融合为单一高分辨率特征图。

**配置**: `in_channels_list=[64, 128, 256, 512], out_channels=256`

**Shape 流**:
```
输入: c1=[B*4,64,120,160], c2=[B*4,128,60,80], c3=[B*4,256,30,40], c4=[B*4,512,15,20]

Lateral convolutions (1x1):
  l4 = Conv(512→256)(c4)       → [B*4, 256, 15, 20]
  l3 = Conv(256→256)(c3)       → [B*4, 256, 30, 40]
  l2 = Conv(128→256)(c2)       → [B*4, 256, 60, 80]
  l1 = Conv(64→256)(c1)        → [B*4, 256, 120, 160]

Top-down pathway:
  l4 = l4
  l3 = l3 + interpolate(l4, size=l3.shape)   → [B*4, 256, 30, 40]
  l2 = l2 + interpolate(l3, size=l2.shape)   → [B*4, 256, 60, 80]
  l1 = l1 + interpolate(l2, size=l1.shape)   → [B*4, 256, 120, 160]

Output convolutions (3x3 + BN + ReLU):
  output = output_conv(l1)     → [B*4, 256, 120, 160]  ★ 使用最高分辨率
```

### 2.4 BEV Encoder

使用可学习的 BEV 查询网格，通过交叉注意力从多视角图像特征中聚合信息。

**配置**:
```python
bev_h = 100
bev_w = 100
bev_embed_dims = 256
num_heads = 8
num_layers = 2   # BEV Encoder 层数
```

**结构**:
```
输入:
  mlvl_feats: [B*4, 256, H_f, W_f] → 投影 → [B, H_f*W_f, 256] (多相机平均)
  bev_queries: [B, 10000, 256] (可学习嵌入)
  reference_points: [B, 10000, 2] (网格归一化坐标)

每层 BEV Encoder Layer:
  [1] Self-Attention: bev_queries 之间交互
      query = LayerNorm(query + MHSA(query, query, query))
  
  [2] Cross-Attention: bev_queries 从图像特征聚合
      query = LayerNorm(query + CrossAttn(query, image_feats, ref_points))
  
  [3] FFN: 特征更新
      query = LayerNorm(query + FFN(query))

输出: [B, 256, 100, 100] (reshape 为 BEV 特征图)
     → 投影到 embed_dims → [B, 10000, 256]
```

### 2.5 Instance Bank (查询初始化)

64 个可学习的查询嵌入和对应的锚点参数。

```python
num_query = 64
embed_dims = 256
anchor_dim = 6  # (cx, cy, cz, w, h, yaw)

# 可学习参数
query_embedding: nn.Embedding(64, 256)   # 语义查询模板
anchor_embedding: nn.Embedding(64, 6)    # 空间锚点先验
```

**初始化**:
- `query_embedding`: 均匀分布 [-0.1, 0.1]
- `anchor_embedding`: 
  - 位置 (cx, cy, cz): 均匀分布 [0, 1]
  - 尺寸 (w, h): 固定为 0.1

**输出**:
```
query: [B, 64, 256]   可学习语义特征
anchor: [B, 64, 6]    (cx, cy, cz, w, h, yaw) 归一化锚点
```

### 2.6 Detection Decoder (4层)

核心检测模块，每层进行 Self-Attention + Cross-Attention + FFN + Refinement。

#### 2.6.1 Decoder Layer 结构

```
输入:
  query: [B, 64, 256]    查询特征
  anchor: [B, 64, 6]     当前锚点
  bev_feat: [B, 10000, 256]  BEV 特征
  reference_points: [B, 64, 2]  归一化参考点

每层操作:
  [1] Self-Attention:
      query = LayerNorm(query + MHSA(query, query, query))
      # 64 个查询之间交互信息
  
  [2] Cross-Attention (DeformableAttention):
      query = LayerNorm(query + DeformableAttn(query, ref_points, bev_feat))
      # 从 BEV 特征中采样聚合信息
  
  [3] FFN:
      query = LayerNorm(query + FFN(query))
      # FFN = Linear(256→512) → ReLU → Linear(512→256)
  
  [4] Refinement:
      anchor_new, cls_pred, occ_pred = RefineModule(query, anchor)
      # 根据当前特征精化锚点 + 预测分类和占用

输出:
  query: [B, 64, 256]       更新后的查询特征
  anchor: [B, 64, 6]        精化后的锚点
  cls_pred: [B, 64, 3]      类型 logits
  occ_pred: [B, 64, 2]      占用 logits
```

#### 2.6.2 Deformable Attention (可变形注意力)

Cross-Attention 使用可变形采样，从 BEV 特征中自适应聚合信息。

```
输入:
  query: [B, N_q, 256]
  reference_points: [B, N_q, 2]  归一化坐标 [0, 1]
  key_value: [B, N_kv, 256]

Step 1 — 计算 Q:
  q = Linear(256→256)(query) → reshape → [B, 8, 64, 32]

Step 2 — 计算采样偏移:
  offsets = Linear(256→8*4*2)(query) → sigmoid*2-1 → [B, 64, 8, 4, 2]
  # 每个查询、每个头、4 个采样点、2D 偏移

Step 3 — 计算注意力权重:
  attn_weights = Linear(256→8*4)(query) → softmax → [B, 64, 8, 4]
  # 在 4 个采样点之间 softmax

Step 4 — 采样特征:
  sample_points = reference_points + offsets  → clamp [0, 1]
  sampled = grid_sample(bev_feat, sample_points) → [B, 64, 8, 32]

Step 5 — 加权聚合:
  weighted = (sampled * attn_weights).sum(dim=3) → [B, 64, 8, 32]
  output = reshape → Linear(256→256) → [B, 64, 256]
```

#### 2.6.3 Refinement Module (迭代预测)

每层 Decoder 根据查询特征输出多分支预测。

```
输入:
  query: [B, 64, 256]
  anchor: [B, 64, 6]  (内部迭代用)

锚点回归分支 (内部更新):
  delta = Linear(256→256) → ReLU → Linear(256→256) → ReLU → Linear(256→6)
  new_anchor = anchor + delta  (位置相加, 尺寸指数缩放)

分类分支: 平行/垂直/倾斜 (3类)
  cls_logits = Linear(256→256) → ReLU → Linear(256→3)  → [B, 64, 3]

占用分支: 占用/空闲 (2类)
  occ_logits = Linear(256→256) → ReLU → Linear(256→2)  → [B, 64, 2]

模糊分支: 清晰/模糊 (2类)
  fuzzy_logits = Linear(256→256) → ReLU → Linear(256→2)  → [B, 64, 2]

坐标分支: sigmoid 归一化 (4角点×2)
  raw_coords = Linear(256→256) → ReLU → Linear(256→8)
  coords = sigmoid(raw_coords)  → [B, 64, 8]  ∈ [0, 1]

输出:
  new_anchor: [B, 64, 6]     (内部迭代)
  cls_logits: [B, 64, 3]
  occ_logits: [B, 64, 2]
  fuzzy_logits: [B, 64, 2]
  coords: [B, 64, 8]         (sigmoid 归一化坐标)
```

堆叠后最终输出: `[num_layers, B, num_query, dim]`

#### 2.6.4 Decoder 完整流程

```
Layer 0:
  query, anchor = instance_bank(B)           # 初始化
  query → Self-Attn → Cross-Attn → FFN
  anchor, cls, occ = Refine(query, anchor)   # 第1次精化
  → 输出 (anchor_0, cls_0, occ_0)

Layer 1:
  ref_points = normalize(anchor_0)
  query → Self-Attn → Cross-Attn → FFN
  anchor, cls, occ = Refine(query, anchor_0) # 第2次精化
  → 输出 (anchor_1, cls_1, occ_1)

Layer 2:
  ref_points = normalize(anchor_1)
  query → Self-Attn → Cross-Attn → FFN
  anchor, cls, occ = Refine(query, anchor_1) # 第3次精化
  → 输出 (anchor_2, cls_2, occ_2)

Layer 3:
  ref_points = normalize(anchor_2)
  query → Self-Attn → Cross-Attn → FFN
  anchor, cls, occ = Refine(query, anchor_2) # 第4次精化
  → 输出 (anchor_3, cls_3, occ_3)  ★ 最终输出
```

### 2.7 角点解码

从锚点参数 (cx, cy, cz, w, h, yaw) 解码出 4 个角点坐标。

```
输入: anchor [N, 6] = (cx, cy, cz, w, h, yaw)

Step 1 — 局部坐标 (4个角点):
  local = [(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)]  → [N, 4, 2]

Step 2 — 旋转:
  cos_y = cos(yaw), sin_y = sin(yaw)
  rot = [[cos_y, -sin_y], [sin_y, cos_y]]  → [N, 2, 2]
  rotated = rot @ local.T → [N, 4, 2]

Step 3 — 平移:
  corners = rotated + (cx, cy)  → [N, 4, 2]

输出: 4 个角点的 BEV 坐标 (米)
```

---

## 3. 数据规范

### 3.1 输入数据

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `imgs` | `[B, 4, 3, 480, 640]` | float32 | 4路环视相机 RGB (归一化 [0,1]) |
| `intrinsic` | `[B, 4, 3, 3]` | float32 | 4路相机内参矩阵 |
| `extrinsic` | `[B, 4, 4, 4]` | float32 | 4路相机外参矩阵 (world-to-camera) |

**相机说明**:
- Cam 0: 前视 (front), 朝向 +X
- Cam 1: 后视 (rear), 朝向 -X
- Cam 2: 左视 (left), 朝向 -Y
- Cam 3: 右视 (right), 朝向 +Y

### 3.2 Ground Truth 标注

每个样本包含 1~N_gt 个车位标注 (N_gt 可变):

| 字段 | Shape | 类型 | 说明 |
|------|-------|------|------|
| `corners` | `[N_gt, 4, 2]` | float32 | 4个角点 BEV 坐标 (米) |
| `types` | `[N_gt]` | int64 | 车位类型 (0=平行, 1=垂直, 2=倾斜, 见 §4.1) |
| `occupied` | `[N_gt]` | int64 | 占用状态 (0=空闲, 1=占用) |
| `fuzzy` | `[N_gt]` | int64 | 边界清晰度 (0=清晰, 1=模糊) |

### 3.3 推理输出

```python
# outputs: Dict with stacked tensors
outputs = {
    "cls_logits": Tensor[4, B, 64, 3],     # 分类 logits (平行/垂直/倾斜)
    "occ_logits": Tensor[4, B, 64, 2],     # 占用 logits (占用/空闲)
    "fuzzy_logits": Tensor[4, B, 64, 2],   # 模糊 logits (清晰/模糊)
    "coords": Tensor[4, B, 64, 8],         # sigmoid 归一化坐标 (4角点×2)
}
```

**说明**:
- `coords` 经 sigmoid 归一化到 [0, 1]，需要反归一化才能得到实际坐标 (米)
- 4 层输出全部可用，推理时通常使用最后一层 `outputs['cls_logits'][-1]`

---

## 4. 标签体系

### 4.1 车位类型分类 (3类)

| ID | 名称 | 说明 | 典型尺寸 (宽×长) |
|----|------|------|------------------|
| 0 | PARALLEL | 平行车位 | 2.0m × 6.0m |
| 1 | PERPENDICULAR | 垂直车位 | 2.5m × 5.0m |
| 2 | ANGLED | 斜列车位 (45°) | 2.5m × 5.0m |

### 4.2 占用状态 (2类)

| ID | 名称 | 说明 |
|----|------|------|
| 0 | FREE | 空闲 (可泊入) |
| 1 | OCCUPIED | 占用 (已有车辆或障碍物) |

### 4.3 边界清晰度 (2类)

| ID | 名称 | 说明 |
|----|------|------|
| 0 | CLEAR | 清晰 (车位标线清楚可辨) |
| 1 | FUZZY | 模糊 (车位标线不清或无标线) |

### 4.4 锚点参数 (6维)

| 维度 | 说明 | 单位 |
|------|------|------|
| cx | 中心 X 坐标 | 米 |
| cy | 中心 Y 坐标 | 米 |
| cz | 中心 Z 坐标 | 米 (通常为 0) |
| w | 宽度 | 米 |
| h | 长度 | 米 |
| yaw | 朝向角 | 弧度 |

---

## 5. 训练规范

### 5.1 损失函数

4 层解码器输出全部参与 loss 计算 (Deep Supervision)，最后一层权重 1.0，前面层权重递减 (0.5^k)。

| 损失项 | 类型 | 权重 | 预测 Shape | 标签 |
|--------|------|------|------------|------|
| `loss_cls` | FocalLoss (γ=2, α=0.25) | 2.0 | `[B,64,3]` | GT types |
| `loss_coord` | SmoothL1Loss | 5.0 | `[N_pos,8]` | GT corners (归一化) |
| `loss_occupancy` | CrossEntropy | 2.0 | `[N_pos,2]` | GT occupied |
| `loss_fuzzy` | CrossEntropy | 1.0 | `[N_pos,2]` | GT fuzzy |

**总 Loss**:
```
L_layer = 2.0*cls + 5.0*coord + 2.0*occupancy + 1.0*fuzzy
L_total = Σ_{layer=0}^{3} (0.5^(3-layer) * L_layer)
```

**GT 匹配**: 使用最近邻匹配 (距离 < 5m)，正样本计算所有损失，负样本仅计算分类损失。

### 5.2 优化器

| 参数 | 值 |
|------|-----|
| 优化器 | AdamW |
| 学习率 | 1e-4 |
| weight_decay | 0.01 |
| betas | (0.9, 0.999) |
| lr_scheduler | CosineAnnealing (warmup 200 iters) |
| grad_clip | max_norm=5.0 |

### 5.3 训练流程

```python
for epoch in range(max_epochs=10):
    for batch in dataloader:
        # Forward
        losses = model.forward_train(
            imgs=batch['imgs'],           # [B, 4, 3, 480, 640]
            intrinsic=batch['intrinsic'], # [B, 4, 3, 3]
            extrinsic=batch['extrinsic'], # [B, 4, 4, 4]
            gt_targets=batch['gt_targets'],
        )
        total_loss = losses['total_loss']
        
        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        lr_scheduler.step()
```

---

## 6. 推理规范

### 6.1 推理模式

```python
model.eval()
with torch.no_grad():
    results = model.inference(
        imgs=imgs,                           # [B, 4, 3, 480, 640]
        intrinsic=intrinsic,                 # [B, 4, 3, 3]
        extrinsic=extrinsic,                 # [B, 4, 4, 4]
    )
```

### 6.2 推理流程

```
1. 图像特征提取: ResNet34 → FPN
2. BEV 编码: BEV Encoder → [B, 10000, 256]
3. 查询初始化: Instance Bank → 64 queries + 64 anchors
4. 4层 Decoder 前向传播 (迭代精化)
5. 输出:
   outputs = {
       'cls_logits': [4, B, 64, 3],     # 分类
       'occ_logits': [4, B, 64, 2],     # 占用
       'fuzzy_logits': [4, B, 64, 2],   # 模糊
       'coords': [4, B, 64, 8],         # sigmoid归一化坐标
   }
6. 后处理 (使用最后一层):
   - cls = cls_logits[-1].argmax(dim=-1)
   - occ = occ_logits[-1].argmax(dim=-1)
   - fuzzy = fuzzy_logits[-1].argmax(dim=-1)
   - coords = coords[-1]  (已 sigmoid, ∈ [0,1])
   - 反归一化: 实际坐标 = coords * range + min
7. 返回 outputs Dict
```

### 6.3 单帧推理

本模型为单帧检测模型，无时序建模。每帧独立推理，不依赖历史帧信息。

---

## 7. 部署约束

### 7.1 Ascend NPU 兼容性

- 避免使用 NPU 不支持的算子 (如 `torch.unique`, 部分 `scatter` 操作)
- `grid_sample` 需确认 NPU 支持情况，必要时替换为手动双线性插值
- BN 使用 `SyncBN` 以支持分布式训练
- 优先使用 `torch_npu` 提供的 NPU 加速算子
- 可变形注意力中的采样操作需要高效实现

### 7.2 性能目标

| 指标 | 目标值 | 说明 |
|------|--------|------|
| 模型参数量 | ~25M | 包含 Backbone + BEV Encoder + Decoder |
| 单帧推理延迟 | < 30ms | Ascend 910, batch=1 |
| 显存占用 | < 6GB | 训练时, batch=2 |

### 7.3 导出格式

- PyTorch: `model.state_dict()` + `torch.jit.trace`
- ONNX: `torch.onnx.export` (需注意 dynamic_axes)
- CANN: 通过 ATC 工具转换为 OM 模型

---

## 8. 文件结构

```
models/parking-spot/
├── OPENSPEC.md               ← 本文档
├── README.md                 ← 使用说明
├── configs/
│   ├── __init__.py
│   └── default.py            ← 超参数配置
├── data/
│   ├── __init__.py
│   └── mock_dataset.py       ← Mock 环视数据集
├── models/
│   ├── __init__.py
│   ├── backbone.py           ← ResNet34 骨干网络
│   ├── neck.py               ← FPN 多尺度融合
│   ├── bev_encoder.py        ← BEV 编码器
│   ├── instance_bank.py      ← 64个可学习查询
│   ├── deformable.py         ← 可变形注意力
│   ├── decoder.py            ← 4层检测 Decoder
│   ├── refine.py             ← 迭代 Box Refine
│   ├── loss.py               ← 多层辅助损失
│   └── parking_model.py      ← 主模型
├── train.py                  ← 训练脚本
├── inference.py              ← 推理脚本
└── smoke_test.py             ← 冒烟测试
```

---

## 9. API 接口

### 9.1 模型初始化

```python
from configs.default import get_config
from models.parking_model import ParkingSpotModel

cfg = get_config()
model = ParkingSpotModel(cfg)
```

### 9.2 训练

```python
# 单步训练
losses = model.forward_train(
    imgs=imgs,                    # [B, 4, 3, 480, 640]
    intrinsic=intrinsic,          # [B, 4, 3, 3]
    extrinsic=extrinsic,          # [B, 4, 4, 4]
    gt_targets=gt_targets,        # List[Dict]
)
total_loss = losses['total_loss']
total_loss.backward()
```

### 9.3 推理

```python
# 单帧推理
outputs = model.inference(
    imgs=imgs,
    intrinsic=intrinsic,
    extrinsic=extrinsic,
)
# outputs = {
#     'cls_logits': Tensor[4, B, 64, 3],     # 分类 logits
#     'occ_logits': Tensor[4, B, 64, 2],     # 占用 logits
#     'fuzzy_logits': Tensor[4, B, 64, 2],   # 模糊 logits
#     'coords': Tensor[4, B, 64, 8],         # sigmoid归一化坐标
# }

# 使用最后一层输出
cls = outputs['cls_logits'][-1].argmax(dim=-1)     # [B, 64]
occ = outputs['occ_logits'][-1].argmax(dim=-1)     # [B, 64]
fuzzy = outputs['fuzzy_logits'][-1].argmax(dim=-1) # [B, 64]
coords = outputs['coords'][-1]                     # [B, 64, 8]  ∈ [0, 1]

# 反归一化到米
coords_meters = coords * (range_max - range_min) + range_min
```

### 9.4 Mock 数据

```python
from data.mock_dataset import MockParkingDataset, get_mock_dataloader

dataloader = get_mock_dataloader(
    num_samples=100,
    batch_size=2,
    num_cams=4,
    img_h=480,
    img_w=640,
)
for batch in dataloader:
    imgs = batch['imgs']              # [B, 4, 3, 480, 640]
    intrinsic = batch['intrinsic']    # [B, 4, 3, 3]
    extrinsic = batch['extrinsic']    # [B, 4, 4, 4]
    gt_targets = batch['gt_targets']  # List[Dict]
```

---

*本规范文档定义了基于 Sparse4D / Deformable DETR 范式的泊车车位检测模型。*
