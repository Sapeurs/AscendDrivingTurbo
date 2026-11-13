# NPU Tensor 合并优化案例集

> 本文系统梳理华为昇腾 NPU 上"小 Tensor 逐个下发算子"的性能反模式与优化方案。
> 核心原理：将多个小 Tensor 通过 `torch.stack` / `torch.cat` 拼成大 Tensor 一次性计算，
> 算子调度次数从 N 降为 1，Cube 利用率提升，AI Core Free Time 降低。

---

## 目录

- [一、小样本批量搬运（最高优先级）](#一小样本批量搬运最高优先级)
- [二、多路 loss 合并](#二多路-loss-合并)
- [三、多尺度特征塔合并](#三多尺度特征塔合并)
- [四、逐 token / 逐样本后处理](#四逐-token--逐样本后处理)
- [五、碎片化 cat（循环 append 后 cat）](#五碎片化-cat循环-append-后-cat)
- [附录：排查清单](#附录排查清单)
- [附录：影响评估总表](#附录影响评估总表)

---

## 影响评估分级标准

| 等级 | 标识 | 判定标准 | 行动建议 |
|------|------|---------|---------|
| **P0 关键** | 🔴 | 单步影响 > 0.3s，或 N 次调度可合并为 1 次，或修复后收益 > 3% | **必须立即修复** |
| **P1 重要** | 🟡 | 单步影响 0.05-0.3s，或在代码中出现 ≥ 3 处，或修复成本低收益明确 | **应尽快修复** |
| **P2 一般** | 🟢 | 单步影响 < 0.05s，或出现频次低，或修复需要较大改动 | **有时间再修** |

> 每个案例的严重度标注在标题下方，格式为 `严重度：🔴/🟡/🟢 | 预估收益：X%`。

---

## 一、小样本批量搬运（最高优先级）

> NPU 的算子调度开销对小 Tensor 极不友好。一堆小 Tensor 各自下发算子 = 多次调度、每次 Cube 都不饱和；
> 拼成一个大 Tensor 一次算，调度次数降为 1，Cube 利用率上来，Free Time 自然下去。

### 案例 1.1：list comprehension 逐个搬运 + 逐个计算后 cat

> **严重度：🔴 P0 关键** | **预估收益：3-8%**（N 次调度 → 1 次，Cube 利用率显著提升）

**问题代码**：
```python
# 反模式：N 次小核 + N 次调度
outs = [f(t.to(device)) for t in tiny_list]   # N 次小核 + N 次调度
res = torch.cat(outs)
```

**根因**：
- `tiny_list` 中每个小 Tensor 独立 `.to(device)` → N 次独立 H2D 传输
- 每个小 Tensor 独立调用 `f()` → N 次算子调度，每次 Cube 不饱和
- `torch.cat` 再做一次合并 → 额外的内存分配和数据拷贝
- NPU 缺乏海量线程掩盖 → 每次 Launch 的固定开销无法被并行计算掩盖

**性能影响**：
- N 个小 Tensor → N 次算子调度 + N 次 H2D + 1 次 cat
- 每次调度的固定开销约 10-50μs，N=100 → 1-5ms 纯调度开销
- Cube 利用率低 → AI Core Free Time 高

**修复方案**：
```python
# 正模式：一次搬运 + 一次大核
big = torch.stack(tiny_list).to(device)        # 一次搬运
res = f(big)                                   # 一次大核
```

**修复要点**：
- `torch.stack` 在 CPU 端完成拼接（零 H2D 开销）
- 一次 `.to(device)` 传输整个大 Tensor → 1 次 H2D
- `f()` 一次处理整个大 Tensor → 1 次算子调度，Cube 满载
- 如果 `f` 的输出维度与输入不同，可能需要在 `f` 内部处理 batch 维度

**注意事项**：
- 所有小 Tensor 形状必须相同才能 `stack`
- 如果形状不同，考虑 `pad_sequence` 后再 stack，或按形状分组 stack
- stack 后显存占用可能增加，需确认显存余量

---

### 案例 1.2：逐个 `.to(device)` 后逐个计算

> **严重度：🔴 P0 关键** | **预估收益：3-5%**（消除 N 次碎片化 H2D + N 次调度）

**问题代码**：
```python
# 反模式：逐个搬运 + 逐个计算
results = []
for t in tensor_list:
    t_dev = t.to(device)           # 每次独立 H2D
    out = model(t_dev)             # 每次独立算子调度
    results.append(out)
results = torch.stack(results)
```

**根因**：
- 循环内逐个 `.to(device)` → N 次碎片化 H2D，每次事务开销 >> 数据量
- 循环内逐个 `model()` → N 次前向计算，每次 Cube 不饱和
- 无法利用 NPU 异步流水线

**修复方案**：
```python
# 正模式：批量搬运 + 批量计算
batch = torch.stack(tensor_list).to(device)    # 1 次 H2D
results = model(batch)                          # 1 次前向
```

---

### 案例 1.3：多卡数据逐卡搬运后逐卡计算

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（多卡场景 N 次调度 → 1 次）

**问题代码**：
```python
# 反模式：逐卡搬运 + 逐卡计算
outputs = []
for i, gpu_data in enumerate(data_per_gpu):
    out = model(gpu_data.to(f'npu:{i}'))       # 逐卡搬运 + 逐卡计算
    outputs.append(out)
```

**修复方案**：
```python
# 正模式：统一搬运到主设备，批量计算后分发
batch = torch.stack(data_per_gpu).to('npu:0')  # 统一搬运
outputs = model(batch)                          # 批量计算
# 如需分发到各卡，用 Scatter 通信原语
```

---

## 二、多路 loss 合并

> 多路 loss 逐项标量相加会触发多个标量同步点。stack 后一次 sum 可以保持张量运算，
> 减少标量同步，让 NPU 流水线更连续。

### 案例 2.1：多路 loss 标量逐项相加

> **严重度：🔴 P0 关键** | **预估收益：1-3%**（多个标量触发点 → 1 次张量 sum）

**问题代码**：
```python
# 反模式：逐项标量相加（多个标量触发点）
loss = loss_ce + loss_reg + loss_aux
```

**根因**：
- 每个 `loss_xxx` 是标量 Tensor，`+` 运算触发独立的算子调度
- 3 路 loss → 2 次 `+` → 2 次标量加法调度
- 标量运算 Cube 利用率极低，几乎全是调度开销
- 如果 loss 项更多（如 5-10 路），开销线性增长

**修复方案**：
```python
# 正模式：stack 后一次 sum（保持张量，减少标量同步）
loss = torch.stack([loss_ce, loss_reg, loss_aux]).sum()
```

**修复要点**：
- `torch.stack` 将 3 个标量拼成 `(3,)` 的 1D Tensor
- `.sum()` 一次完成所有加法 → 1 次算子调度
- 保持张量运算，避免标量同步点

---

### 案例 2.2：带权 loss 逐项相加

> **严重度：🟡 P1 重要** | **预估收益：1-2%**（N 次标量乘加 → 1 次向量点积）

**问题代码**：
```python
# 反模式：逐项标量加权相加
loss = w1 * loss_ce + w2 * loss_reg + w3 * loss_aux + w4 * loss_aux2
```

**修复方案**：
```python
# 正模式：stack 后一次加权求和
losses = torch.stack([loss_ce, loss_reg, loss_aux, loss_aux2])
weights = torch.tensor([w1, w2, w3, w4], device=losses.device)
loss = (losses * weights).sum()
```

---

### 案例 2.3：循环内逐个 loss 累加

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（循环 N 次标量加 → 1 次 stack sum）

**问题代码**：
```python
# 反模式：循环内逐个 loss 累加
total_loss = torch.tensor(0.0, device=device)
for loss_item in loss_list:
    total_loss = total_loss + loss_item        # 每次循环 1 次标量加法调度
```

**修复方案**：
```python
# 正模式：stack 后一次 sum
total_loss = torch.stack(loss_list).sum()
```

---

## 三、多尺度特征塔合并

> 多尺度特征逐个过 BN / 激活 = 每个尺度一次算子调度。同形状 stack 成大张量后，
> BN / 激活一次算完再拆，调度次数从 S 降为 1。

### 案例 3.1：多尺度特征逐个过 BN + 激活

> **严重度：🔴 P0 关键** | **预估收益：2-5%**（S 次调度 → 1 次）

**问题代码**：
```python
# 反模式：逐个尺度过 BN / 激活
feats = [act(bn(p)) for p in pyramid]          # S 次调度
```

**根因**：
- `pyramid` 包含 S 个尺度的特征图，每个形状可能为 `(B, C, H_s, W_s)`
- 逐个调用 `bn()` + `act()` → S × 2 次算子调度
- 每次调度 Cube 利用率取决于特征图大小，小尺度特征利用率低

**修复方案**：
```python
# 正模式：同形状 stack 成大张量，BN / 激活一次算完再拆
feats = torch.stack(pyramid)        # (S, B, C, H, W)
feats = act(bn(feats))              # 1 次 BN + 1 次 act
feats = list(feats)                 # 拆回 list（如后续需要逐尺度处理）
```

**修复要点**：
- 所有尺度特征形状必须相同才能 `stack`
- `stack` 后 BN 的统计维度需要正确设置（BN 应在 `B` 维度上统计，而非 `S` 维度）
- 如果 BN 是 `BatchNorm2d`，stack 后变为 5D `(S, B, C, H, W)`，需要 reshape 为 `(S*B, C, H, W)`

**变体（形状不同时）**：
```python
# 如果不同尺度形状不同，按相同形状分组 stack
groups = group_by_shape(pyramid)   # 按形状分组
results = []
for group in groups:
    stacked = torch.stack(group)    # 同形状的 stack
    stacked = act(bn(stacked))
    results.extend(list(stacked))
```

---

### 案例 3.2：多尺度特征逐个过卷积

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（S 次卷积调度 → 1 次）

**问题代码**：
```python
# 反模式：逐个尺度过卷积
feats = [conv(p) for p in pyramid]             # S 次卷积调度
```

**修复方案**：
```python
# 正模式：stack 后一次卷积（需确保 conv 支持 batch 维度）
feats = torch.stack(pyramid)                    # (S, B, C, H, W)
S, B, C, H, W = feats.shape
feats = feats.view(S * B, C, H, W)              # reshape 为 (S*B, C, H, W)
feats = conv(feats)                              # 1 次卷积
feats = feats.view(S, B, -1, H, W)              # 拆回
```

---

### 案例 3.3：逐尺度注意力计算

> **严重度：🟡 P1 重要** | **预估收益：1-3%**

**问题代码**：
```python
# 反模式：逐尺度计算注意力
attn_outputs = [attention(p) for p in multi_scale_features]
```

**修复方案**：
```python
# 正模式：stack 后一次注意力计算
stacked = torch.stack(multi_scale_features)     # (S, B, C, H, W)
S, B, C, H, W = stacked.shape
stacked = stacked.view(S * B, C, H, W)
attn_out = attention(stacked)
attn_outputs = attn_out.view(S, B, -1, H, W)
```

---

## 四、逐 token / 逐样本后处理

> 逐 token 或逐样本调用算子 = 每次一个极小的 Tensor。stack 成大 Tensor 后一次处理，
> 调度次数从 N 降为 1。

### 案例 4.1：逐 token 后处理

> **严重度：🔴 P0 关键** | **预估收益：2-5%**（N 次 token 调度 → 1 次）

**问题代码**：
```python
# 反模式：逐 token 调用后处理函数
processed = [postprocess(token) for token in tokens]   # N 次调度
```

**修复方案**：
```python
# 正模式：stack 后一次处理
token_batch = torch.stack(tokens)                # (N, ...)
processed = postprocess(token_batch)             # 1 次调度
```

---

### 案例 4.2：逐样本推理后 cat

> **严重度：🔴 P0 关键** | **预估收益：3-8%**（N 次前向 → 1 次 batch 前向）

**问题代码**：
```python
# 反模式：逐样本前向，再 cat
outs = [model(x.unsqueeze(0)) for x in batch]   # N 次前向调度
result = torch.cat(outs, dim=0)
```

**修复方案**：
```python
# 正模式：batch 前向
result = model(batch)                            # 1 次前向（batch 已含 batch 维度）
```

---

### 案例 4.3：逐 anchor 计算 loss

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（A 次 loss 调度 → 1 次）

**问题代码**：
```python
# 反模式：逐 anchor 计算 loss
losses = [loss_fn(pred[a], target[a]) for a in range(num_anchors)]
total_loss = torch.stack(losses).sum()
```

**修复方案**：
```python
# 正模式：批量计算 loss
total_loss = loss_fn(pred, target).sum()        # 一次计算所有 anchor 的 loss
```

---

### 案例 4.4：逐 query 注意力计算

> **严重度：🟡 P1 重要** | **预估收益：1-3%**

**问题代码**：
```python
# 反模式：逐 query 调用 attention
attn_outputs = []
for q in queries:
    attn_out = cross_attention(q, kv)
    attn_outputs.append(attn_out)
attn_outputs = torch.stack(attn_outputs)
```

**修复方案**：
```python
# 正模式：batch attention
attn_outputs = cross_attention(queries, kv)     # 支持 batch query 的注意力
```

---

## 五、碎片化 cat（循环 append 后 cat）

> 循环内逐个 append 结果，最后 cat = N 次独立计算 + 1 次 cat。
> 如果计算可批量，直接 stack 输入一次计算更高效。

### 案例 5.1：循环 append + cat（计算可批量场景）

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（N 次计算 + 1 次 cat → 1 次批量计算）

**问题代码**：
```python
# 反模式：循环 append + cat
outputs = []
for x in chunks:
    out = transform(x)                          # N 次独立计算
    outputs.append(out)
result = torch.cat(outputs, dim=0)              # 1 次 cat（额外内存拷贝）
```

**修复方案**：
```python
# 正模式：stack 后一次计算
batch = torch.stack(chunks)                     # 或 torch.cat 如果维度对齐
result = transform(batch)                        # 1 次计算
```

---

### 案例 5.2：逐 head 输出 cat

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（H 次计算 + cat → 1 次批量计算）

**问题代码**：
```python
# 反模式：逐 head 计算 + cat
head_outputs = []
for head in self.heads:
    out = head(x)                                # H 次独立计算
    head_outputs.append(out)
result = torch.cat(head_outputs, dim=-1)
```

**修复方案**：
```python
# 正模式：合并 head 权重，一次计算
# 如果所有 head 结构相同，可以合并权重矩阵
weight = torch.cat([head.weight for head in self.heads], dim=0)  # 预计算
bias = torch.cat([head.bias for head in self.heads], dim=0)      # 预计算
result = F.linear(x, weight, bias)                               # 1 次计算
```

---

### 案例 5.3：逐层特征收集 + cat

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（通常各层计算不可合并）

**问题代码**：
```python
# 反模式：逐层收集 + cat
features = []
for layer in self.layers:
    x = layer(x)
    features.append(x)
features = torch.cat(features, dim=1)
```

**说明**：
- 各层计算有依赖关系（`x = layer(x)`），无法直接合并
- cat 本身开销不大，主要开销在各层计算
- 如果各层结构相同且无依赖，可以考虑合并

**修复方案**（仅当各层独立时）：
```python
# 如果各层独立（无 x = layer(x) 依赖）
features = torch.cat([layer(x) for layer in self.layers], dim=1)
# 更进一步：合并权重
```

---

## 附录：排查清单

### P0：小样本批量搬运

- [ ] 是否有 `[f(t.to(device)) for t in list]` 模式？（应改为 `f(torch.stack(list).to(device))`）
- [ ] 是否有循环内逐个 `.to(device)` 后逐个计算？（应改为批量 stack + to + 计算）
- [ ] 是否有 `[model(x.unsqueeze(0)) for x in batch]`？（应改为 `model(batch)`）

### P0：多路 loss 合并

- [ ] 是否有 `loss = loss_a + loss_b + loss_c` 逐项标量相加？（应改为 `torch.stack([...]).sum()`）
- [ ] 是否有循环内逐个 loss 累加？（应改为 `torch.stack(loss_list).sum()`）

### P0：多尺度特征塔合并

- [ ] 是否有 `[act(bn(p)) for p in pyramid]`？（应改为 `act(bn(torch.stack(pyramid)))`）
- [ ] 是否有逐尺度独立卷积/注意力计算？（应改为 stack 后批量计算）

### P1：逐 token / 逐样本后处理

- [ ] 是否有 `[postprocess(token) for token in tokens]`？（应改为 `postprocess(torch.stack(tokens))`）
- [ ] 是否有逐 anchor 计算 loss？（应改为批量 loss_fn）
- [ ] 是否有逐 query 注意力计算？（应改为 batch attention）

### P1：碎片化 cat

- [ ] 是否有循环 append + cat（计算可批量场景）？（应改为 stack 后一次计算）
- [ ] 是否有逐 head 输出 cat？（应合并权重后一次计算）

### P2：其他

- [ ] 是否有逐层特征收集 + cat？（通常不可合并，视情况优化）

---

## 附录：影响评估总表

### 🔴 P0 关键（必须立即修复）— 7 个案例

| 案例 | 问题模式 | 预估收益 | 说明 |
|------|---------|---------|------|
| 1.1 | list comp 逐个搬运 + 逐个计算后 cat | 3-8% | N 次调度 → 1 次 |
| 1.2 | 逐个 `.to(device)` 后逐个计算 | 3-5% | N 次 H2D + N 次调度 → 1 次 |
| 2.1 | 多路 loss 标量逐项相加 | 1-3% | 多个标量触发点 → 1 次张量 sum |
| 3.1 | 多尺度特征逐个过 BN/激活 | 2-5% | S 次调度 → 1 次 |
| 4.1 | 逐 token 后处理 | 2-5% | N 次调度 → 1 次 |
| 4.2 | 逐样本推理后 cat | 3-8% | N 次前向 → 1 次 batch 前向 |

### 🟡 P1 重要（应尽快修复）— 8 个案例

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 1.3 | 多卡数据逐卡搬运后逐卡计算 | 2-4% |
| 2.2 | 带权 loss 逐项相加 | 1-2% |
| 2.3 | 循环内逐个 loss 累加 | 1-3% |
| 3.2 | 多尺度特征逐个过卷积 | 1-3% |
| 3.3 | 逐尺度注意力计算 | 1-3% |
| 4.3 | 逐 anchor 计算 loss | 1-3% |
| 4.4 | 逐 query 注意力计算 | 1-3% |
| 5.1 | 循环 append + cat（可批量） | 2-4% |
| 5.2 | 逐 head 输出 cat | 1-3% |

### 🟢 P2 一般（有时间再修）— 1 个案例

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 5.3 | 逐层特征收集 + cat | < 1% |

---

## NPU vs GPU 关键差异

| 差异点 | GPU (CUDA) | NPU (Ascend 910B) |
|--------|-----------|-------------------|
| 小算子调度开销 | 海量线程掩盖 | 调度开销更敏感，Cube 利用率易受影响 |
| 标量运算效率 | 相对小 Tensor 也有开销 | 标量同步点开销更显著 |
| H2D 碎片化传输 | PCIe 带宽较充裕 | ARM CPU 搬运能力弱，碎片化传输代价更大 |
| Cube/SM 利用率 | SM 利用率对小 Tensor 也有一定保证 | Cube 利用率对小 Tensor 极低，Free Time 高 |

## 通用建议

| 建议 | 说明 |
|------|------|
| **能用 stack 就不循环** | 多个相同形状的小 Tensor，优先 stack 后一次处理 |
| **loss 合并用 stack+sum** | 多路 loss 用 `torch.stack([...]).sum()` 替代逐项 `+` |
| **特征塔合并处理** | 同形状多尺度特征 stack 后一次过 BN/激活/卷积 |
| **batch 优先** | 逐样本/逐 token 处理改为 batch 处理 |
| **注意显存增量** | stack 后大 Tensor 需连续内存，确认显存余量 |
| **注意形状对齐** | 不同形状的 Tensor 需先 padding 或分组后再 stack |

---

> **文档版本**：v1.0.0
> **最后更新**：2026-11-13
> **案例总数**：16 个独立案例（🔴 P0: 6 个, 🟡 P1: 9 个, 🟢 P2: 1 个）
