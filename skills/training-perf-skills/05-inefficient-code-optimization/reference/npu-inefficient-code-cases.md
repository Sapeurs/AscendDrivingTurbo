# NPU 低效代码案例集

> 本文系统梳理华为昇腾 NPU 上常见的低效**代码写法**与性能陷阱，全部来自实际项目训练/推理优化过程中发现的真实案例。用于其他项目逐条排查代码中的 NPU 低效点。

---

## 目录

- [一、D2H / H2D 同步反模式（最高优先级）](#一d2h--h2d-同步反模式最高优先级)
- [二、碎片化设备间拷贝](#二碎片化设备间拷贝)
- [三、算子在 NPU 上的效率差异](#三算子在-npu-上的效率差异)
- [四、CPU 端低效算法](#四cpu-端低效算法)
- [五、非连续 Tensor 与隐式数据拷贝](#五非连续-tensor-与隐式数据拷贝)
- [六、小 Tensor + 高 Kernel Launch 开销](#六小-tensor--高-kernel-launch-开销)
- [七、数据流水线代码问题](#七数据流水线代码问题)
  - [7.1-7.4 基础数据加载问题](#案例-71npwhere-全量扫描导致-dataloader-阻塞)
  - [7.5-7.6 周期性冲高与复杂数据](#案例-75dataloader-worker-慢处理--round-robin-顺序消费阻塞--周期性冲高)
  - [7.7-7.16 Shapely 几何操作反模式](#案例-77strtree-构建了但未使用--逐点逐多边形线性扫描)
  - [7.17-7.25 DataLoader 源码级反模式（网络调研补充）](#案例-717__getitem__-返回-pil-图像--python-对象--跨进程序列化开销)
- [附录：代码级排查清单](#附录代码级排查清单)
- [附录：影响评估总表](#附录影响评估总表)

---

## 影响评估分级标准

| 等级 | 标识 | 判定标准 | 行动建议 |
|------|------|---------|---------|
| **P0 关键** | 🔴 | 单步影响 > 0.5s，或引发全局退化（Straggler/周期性冲高），或修复后收益 > 5% | **必须立即修复** |
| **P1 重要** | 🟡 | 单步影响 0.1-0.5s，或在代码中出现 ≥ 3 处，或修复成本低收益明确 | **应尽快修复** |
| **P2 一般** | 🟢 | 单步影响 < 0.1s，或出现频次低，或修复需要较大改动 | **有时间再修** |

> 每个案例的严重度标注在标题下方，格式为 `严重度：🔴/🟡/🟢 | 预估收益：X%`。预估收益基于实际项目测量数据或理论分析。

---

## 一、D2H / H2D 同步反模式（最高优先级）

> NPU 与 GPU 最关键的差异：NPU 没有海量线程来掩盖 D2H/H2D 同步开销。GPU 上"免费"的隐式同步操作，在 NPU 上可能导致严重的性能退化。

### 案例 1.1：Python `or` / `and` / `if` 对 0 维 Tensor 触发隐式 `.item()`

> **严重度：🔴 P0 关键** | **预估收益：8-15%**（消除 4000 次 D2H 同步/step = 1.2s）

**问题代码**：
```python
# 反模式：Python or 对 0 维 tensor 触发 .item() → D2H 同步
has_nan = loss.isnan().any() or loss.isinf().any()
#           ^^^^^^^^^^^^^^^^ 此处隐式调用 .item()，触发 D2H 同步

# 反模式：if 判断 0 维 tensor
if loss.isnan():
    loss = torch.tensor(0.0, device=loss.device)
#  ^^^^^^^^^^^^^ 此处隐式调用 .item()，触发 D2H 同步

# 反模式：and 短路
if torch.isfinite(x) and x > 0:
    ...
#  ^^^^^^^^^^^^^^^^^ 此处隐式调用 .item()
```

**根因**：
- Python `or` 需要对左操作数求真值 → 对 0 维 tensor 隐式调用 `.item()` → D2H 同步
- `if tensor:` 同理
- `and` 短路求值同理

**性能影响**：
- 每次 `.item()` 触发一次 D2H 同步，等待 NPU 完成当前所有计算
- 在梯度钩子中，若对每个参数做 `loss.isnan() or loss.isinf()` 检查，2000 个参数 × 2 次 = 4000 次 D2H 同步/step
- 单次 D2H 同步约 300μs，4000 次 = **1.2s/step 纯同步开销**

**修复方案**：
```python
# 方案1：使用 torch.isfinite() 返回 tensor，避免 .item()
loss = torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))

# 方案2：无条件的 nan_to_num（最优，0 次 D2H 同步）
loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

# 方案3：批量检查，一次 D2H
has_problem = not torch.isfinite(loss).all()  # 只有1次 D2H
```

---

### 案例 1.2：`.cpu().op().cuda()` 设备往返

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（消除 2 次 PCIe 往返 + 70% 调度浪费）

**问题代码**：
```python
# 反模式：NPU → CPU → 计算 → NPU，两次 PCIe 往返
combine = rots.matmul(torch.inverse(intrins.cpu()).cuda())
```

**根因**：
- `.cpu()` 将数据从 NPU 拷贝到 CPU（H2D 反向）
- `torch.inverse()` 在 CPU 上计算
- `.cuda()` 将结果拷贝回 NPU（H2D 正向）
- NPU 上 `torch.inverse` 走通用 LU 分解路径，拆解为多个小 Kernel，频繁 Launch

**性能影响**：
- 两次 PCIe 设备往返拷贝
- NPU 缺乏海量线程掩盖 → AI Core 利用率极低 → **70%+ 时间浪费在调度开销**

**修复方案**：
```python
# 方案1（推荐）：直接在 NPU 上计算，消除设备往返
combine = rots.matmul(torch.inverse(intrins))

# 方案2：使用 NPU 专用算子（如果可用）
combine = rots.matmul(mx_driving.npu_inverse_matrix(intrins))
```

---

### 案例 1.3：`torch.tensor().to(device)` 每次创建新 Tensor 触发 H2D

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（取决于循环次数）

**问题代码**：
```python
# 反模式：每次循环创建新 tensor 并搬运
for i in range(1000):
    val = torch.tensor(some_scalar).to('npu:0')  # 每次都触发 H2D
```

**根因**：
- `torch.tensor()` 在 CPU 上创建 tensor
- `.to('npu:0')` 触发 H2D 拷贝
- 循环 1000 次 = 1000 次 H2D 传输

**修复方案**：
```python
# 方案1：预创建 tensor，循环内只更新值
device = torch.device('npu:0')
val = torch.empty(1000, device=device)
for i in range(1000):
    val[i] = some_scalar  # 直接赋值，无 H2D

# 方案2：批量创建
vals = torch.tensor([some_scalar for _ in range(1000)], device=device)
```

---

### 案例 1.4：循环内 `.item()` 逐元素取值

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（N 次 D2H = N × 300μs）

**问题代码**：
```python
# 反模式：循环内逐元素 .item()
for i in range(tensor.size(0)):
    val = tensor[i].item()  # 每次 .item() 触发 D2H
    result.append(val)
```

**性能影响**：
- N 次 `.item()` = N 次 D2H 同步
- 1000 个元素 = 1000 次同步 × 300μs = **0.3s 纯同步开销**

**修复方案**：
```python
# 方案1：一次性 tolist()
result = tensor.tolist()  # 1 次 D2H

# 方案2：如果需要 numpy
result = tensor.cpu().numpy()  # 1 次 D2H
```

---

### 案例 1.5：`forward` 中的 `if x.isnan()` 判断

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（每次 forward 1 次 D2H）

**问题代码**：
```python
# 反模式：forward 中 if 判断触发 D2H
def forward(self, x):
    if x.isnan():  # 隐式 .item()
        x = torch.zeros_like(x)
    return F.normalize(x, dim=-1)
```

**修复方案**：
```python
def forward(self, x):
    x = torch.nan_to_num(x, nan=0.0)  # 无 D2H
    return F.normalize(x, dim=-1)
```

---

### 案例 1.6：`optimizer.step()` 前的 `if (grad==0).all()` 检查

> **严重度：🟡 P1 重要** | **预估收益：1-2%**（每参数 1 次 D2H）

**问题代码**：
```python
# 反模式：检查梯度是否全为 0
if (param.grad == 0).all():
    continue  # 隐式 .item()
optimizer.step()
```

**修复方案**：
```python
# 通常不需要此检查，直接 optimizer.step() 即可
optimizer.step()
```

---

### 案例 1.7：`torch.where` 条件来自 `.item()` 的 Python bool

> **严重度：🟡 P1 重要** | **预估收益：1-2%**

**问题代码**：
```python
# 反模式：condition 是 Python bool（来自 .item()）
mask = torch.where(condition, x, y)
```

**说明**：
- `torch.where` 本身不触发 D2H，但如果 `condition` 是 Python bool（来自 `.item()`），则会
- 在 NPU 上，`torch.where` 的效率也可能不如替代方案

**修复方案**：
```python
# 保持 condition 为 tensor
mask = (condition.float() * x + (1 - condition.float()) * y)
# 或
mask = x.masked_fill(~condition, y)
```

---

### 案例 1.8：推理/生成循环内每层每步 D2H 取值再搬回（同步屏障叠加）

> **严重度：🔴 P0 关键** | **预估收益：20-25%**（Helios 推理实测：同步 5238 → 738 次，150.1s → 7.8s）

**问题代码**：
```python
# 反模式：去噪循环内每层每步 .cpu() 取值判断，再 .to(device) 搬回
for step in range(50):
    for pair in seq_pairs:
        npu_result = model(pair)
        cpu_result = npu_result.detach().cpu()            # 【同步屏障】aclrtSynchronizeStream
        mask = cpu_result > 0.5
        neighbor_idx = torch.where(mask)[1]
        npu_idx = torch.tensor(neighbor_idx, device=device)   # 【又一次 H2D】
```

**根因**：
- NPU 异步执行：CPU 下发命令后立即返回，NPU 按命令队列独立执行
- 一旦 `.cpu()` 读数据，框架必须 `aclrtSynchronizeStream` 等待流中所有排队命令完成（流水线排空），并刷新算子级并行调度缓冲
- 层数 × 去噪步数基数大（如 30 层 × 50 步），每层每步同步 = 数千次同步叠加，相当于每次同步都让 NPU 的"思考深度"归零

**性能影响**（Helios 多视角视频推理实测）：5238 次同步 = 150.1s 纯同步开销；优化后 738 次、7.8s

**修复方案**：
```python
# 1. 预计算：不变的索引/掩码在初始化时算好放在 CPU
cpu_neighbor_indices = build_neighbor_indices(seq_pairs)   # 初始化一次

# 2. 延迟传输：只在真正需要 CPU 数据时才同步一次，而不是每层每步
if need_cpu_check(npu_result):
    cpu_result = npu_result.detach().cpu()

# 3. 配合批量传输（合并多次小传输为一次）进一步减少同步次数
```

---

## 二、碎片化设备间拷贝

> NPU 的 PCIe 带宽利用率对小传输极不友好。GPU 上可以容忍的细碎传输，在 NPU 上会导致严重的带宽浪费。

### 案例 2.1：嵌套循环逐个 `to_device`

> **严重度：🔴 P0 关键** | **预估收益：3-5%**（60+ 次 H2D/step，事务开销 >> 数据）

**问题代码**：
```python
# 反模式：三重循环逐个搬运
for meta in data_['data_metas']:
    map_targets = meta.metainfo['map_targets']
    for key, value in map_targets.items():
        if isinstance(value, list):
            for v in value:
                targets_list[key].append(to_device(v, device))
```

**根因**：
- 三重循环 → 60+ 次独立 H2D 传输/step
- 每次固定事务开销 ~15μs → 事务开销 > 数据本身
- 穿插 Python 循环 → 无法异步 DMA → Overlap 破坏

**修复方案**：
```python
# 收集所有 tensor，批量搬运
all_tensors = []
for meta in data_['data_metas']:
    map_targets = meta.metainfo['map_targets']
    for key, value in map_targets.items():
        if isinstance(value, list):
            all_tensors.extend(value)

# 一次批量搬运
batch_tensors = to_device_batched(all_tensors, device)

# 再分配回原结构
idx = 0
for meta in data_['data_metas']:
    map_targets = meta.metainfo['map_targets']
    for key, value in map_targets.items():
        if isinstance(value, list):
            for i in range(len(value)):
                targets_list[key].append(batch_tensors[idx])
                idx += 1
```

---

### 案例 2.2：DataLoader 中未使用 `non_blocking=True`

> **严重度：🟡 P1 重要** | **预估收益：1-3%**

**问题代码**：
```python
# 反模式：阻塞式数据传输
data = data.to('npu:0')  # 默认 non_blocking=False
```

**修复方案**：
```python
data = data.to('npu:0', non_blocking=True)
```

---

## 三、算子在 NPU 上的效率差异

> NPU 的算子生态不如 CUDA 成熟，某些算子在 NPU 上的实现效率远低于 GPU。

### 案例 3.1：`torch.inverse` LU 分解路径低效

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（70%+ 时间浪费在调度）

**问题代码**：
```python
# 在 GPU 上高效的代码，在 NPU 上可能低效
result = torch.inverse(matrix)  # NPU 上走通用 LU 分解
```

**根因**：
- `torch.inverse` 在 NPU 上未走专用路径
- 拆解为大量小算子，频繁 Launch
- AI Core 利用率极低且断续

**修复方案**：
- 优先使用 NPU 专用算子（如 `mx_driving.npu_inverse_matrix`）
- 避免 `.cpu().cuda()` 往返
- 对于特定场景，考虑自定义算子

---

### 案例 3.2：`reshape` + `permute` + `flatten` 隐式数据拷贝

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（reshape 热点 1.2s）

**问题代码**：
```python
# 反模式：非连续 tensor 上的 view/reshape 触发隐式拷贝
x = x.reshape(B, N, G, C)       # 可能产生非连续 tensor
x = x.permute(0, 2, 1, 3)       # 产生非连续 tensor
x = x.flatten(2)                # 触发隐式 contiguous() → 数据拷贝
```

**根因**：
- `permute` 改变 stride 但不移动数据 → 产生非连续 tensor
- `flatten` 在非连续 tensor 上调用 → 隐式 `contiguous()` → 数据拷贝
- NPU 上额外插入转换算子

**性能影响**：
- 1.2s 的 reshape 热点中，大量时间花在隐式拷贝上

**修复方案**：
```python
# 方案1：使用 view + contiguous + view
x = x.view(B, N, G, C).contiguous().view(B, N, G * C)

# 方案2：合并操作，减少中间步骤
x = x.reshape(B, N, G * C).contiguous()
```

---

### 案例 3.3：`np.where` / `torch.nonzero` 全量扫描

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（O(N×G) → O(N)，消除 Straggler）

**问题代码**：
```python
# 反模式：np.where 逐组全量扫描 O(N×G)
self.group_idx_to_sample_idxs = {
    group_idx: np.where(self.flag == group_idx)[0].tolist()
    for group_idx in range(self.groups_num)
}
```

**根因**：
- `np.where(self.flag == group_idx)` 对每个 group 全量扫描 N 个元素
- G 个 group × N 个元素 = O(N×G) 复杂度
- N=10万 × G=500 → 5000 万次比较

**性能影响**：
- DataLoader 阻塞，CPU 无法及时为 NPU 提供数据
- Straggler 效应：慢节点拖慢全局

**修复方案**：
```python
from collections import defaultdict
self.group_idx_to_sample_idxs = defaultdict(list)
for idx, flag_val in enumerate(self.flag):
    if 0 <= flag_val < self.groups_num:
        self.group_idx_to_sample_idxs[flag_val].append(idx)
```

---

### 案例 3.4：多维高级索引/散射 → 1D index_select / index_copy_（AI_CPU 回退）

> **严重度：🔴 P0 关键** | **预估收益：35-40%**（Helios 推理实测：单点 81ms → 0.17ms，累计 244s → 1.5s）

**问题代码**：
```python
# 反模式：多维高级索引 → NPU 无原生算子 → 回退 AI_CPU（~81ms/call）
x_src = x[rows_b.unsqueeze(1), pos]
q_s = q[rows_b, slots_v]

# 反模式：多维散射赋值（IndexPutV2，~4.4ms/call）
out[rows_b, slots_v] = values
```

**根因**：
- Ascend NPU 的 AI_VECTOR_CORE 为规则访问模式设计（地址 = 基址 + 固定步长），没有通用地址计算单元
- 多维高级索引的访问地址任意随机，无法在硬件层预计算 → torch_npu 回退 AI_CPU 执行（数据 NPU↔CPU 搬移 + CPU 通用指令）
- 回退不仅单次耗时，还持续占用 NPU↔CPU 总线带宽

**性能影响**（Helios 多视角视频推理实测，张量 [45, 2, 512, 3072]）：
- 多维高级索引：~81ms/call → 0.17ms/call，累计 244s → 1.5s
- 多维散射：19.7s → 4.9s
- 该项占整条推理管道耗时的 41.3%，是最大单项瓶颈

**修复方案**：
```python
# 展平前两维 [B, V, L, D] -> [B*V, L, D]，多维索引映射为 1D 线性索引
x_flat = x.reshape(B * V, L, D)
flat_idx = (rows_b.unsqueeze(1) * V + pos).reshape(-1)      # flat = row * V + col
x_src = torch.index_select(x_flat, 0, flat_idx).reshape(n, c, L, D)

# 散射：展平后沿 dim=1 用 index_copy_（映射 ScatterUpdate 算子）
out_flat = out.reshape(out.shape[0], -1, *out.shape[2:])
out_flat.index_copy_(dim=1, index=slots_v.reshape(-1),
                     source=values.reshape(values.shape[0], -1, *values.shape[2:]))
out.copy_(out_flat.reshape(out.shape))
```

**反模式警示**：
- 直接用 `torch.gather` 替代高级索引：需要 materialize 同形状索引张量（本例 1.41 亿元素），内存搬运开销更大（实测 293s，比回退还慢）——不是所有"框架 API 替换"都有益
- 多维 gather 映射 GatherElementsV2，比 1D GatherV3 慢约 200x（见案例 3.5）

---

### 案例 3.5：多维 gather/scatter 的硬件算子映射差异（GatherV3 vs GatherElementsV2）

> **严重度：🟡 P1 重要** | **预估收益：视访问模式而定**（1D gather 比多维 gather 快 ~200x）

**原理**：
- NPU AI_VECTOR_CORE 对 **1D 线性地址空间内的随机访问**有专用硬件单元 GatherV3：地址翻译简化为乘加（`flat_idx = row * stride + col`），支持批量请求合并，实际性能接近连续访问
- **多维 gather/scatter** 需要多维到一维的通用地址映射、跨行访问难以合并请求，无专用单元，退回 GatherElementsV2 / IndexPutV2

**Ascend 910B NPU 算子映射速查表**：

| 访问模式 | 映射算子 | 执行位置 | 实测性能 |
|----------|----------|----------|------|
| 多维高级索引 `x[idx]` | aclnnIndex | **AI_CPU 回退** | ~81ms/call |
| 多维 gather | GatherElementsV2 | AI_VECTOR | ~33ms/call |
| **1D index_select** | **GatherV3** | AI_VECTOR | **~0.17ms/call** |
| 多维散射 `out[idx] = v` | IndexPutV2 | AI_VECTOR | ~4.4ms/call |
| **1D index_copy_** | **ScatterUpdate** | AI_VECTOR | **~1.4ms/call** |

**修复方案**：按案例 3.4 展平为 1D primitive。

**排查方法**：用 Ascend Profiler 收集 trace，检查目标操作映射到的算子名——出现 `aclnnIndex`（AI_CPU 回退）或 GatherElementsV2/IndexPutV2 时，改写为 1D 版本。

**通用化到其它硬件**：
- GPU：Tensor Core 对特定矩阵形状有极致优化，内存访问要求 coalesced
- TPU：XLA 编译器对循环不变量和重复模式有激进融合优化
- CPU：SIMD 向量化充分优化，但随机内存访问同样被惩罚

---

### 案例 3.6：推理阶段 LoRA 分支未融合（每步冗余算子链）

> **严重度：🟡 P1 重要** | **预估收益：5-8%**（Helios 推理实测：Computing 时间减少 42.1s）

**问题代码**：
```python
# 反模式：推理时仍走 LoRA 分支
y_base = F.linear(x, self.weight, self.bias)
lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
y = y_base + lora_out
```

**根因**：
- LoRA 的更新量 `ΔW = scaling × B @ A` 与输入 x 无关，是常量矩阵，可预先融合：`W_fused = W + scaling × B @ A`
- 未融合时每层 forward 额外执行 2 次 MatMul + 1 次 Mul + 1 次 Add + 1 次 Cast；428 层 × 50 步去噪 = 21,400 次前向传播，累积 42.1s

**修复方案**：
```python
with torch.no_grad():
    module.weight.copy_(module.weight + module.scaling * (module.lora_B @ module.lora_A))
del module.lora_A, module.lora_B   # 释放 LoRA 参数显存
# LoRA/PEFT 生态可直接用 module.merge()
```

**注意事项**：融合不可逆（覆盖 W 与 A/B）——保留原始模型用于微调，仅在推理部署时融合。

### 案例 3.7：Linear 层性能优化（in_channels 16 对齐）

> **严重度：🟡 P1 重要** | **预估收益：60倍**（实测单层 Linear 耗时从 12ms 降至 0.2ms）

**问题代码**：
```python
# in_channels = 9
self.linear = nn.Linear(in_channels, self.units, bias=False) 
```

**根因**：
NPU（Neural Processing Unit）在执行矩阵乘法时，硬件底层依赖向量化指令（如 16 宽度的 SIMD 单元），要求参与运算的矩阵维度必须按 16 对齐。当维度不满足 16 的整数倍时，NPU 无法充分利用向量化计算单元，导致：
- 硬件计算单元利用率低下
- 需要额外的标量回退路径处理未对齐的尾部数据
- 内存访问模式不友好，无法触发高效的 burst 读取

**修复方案**：
```python
padded_in_channels = ((in_channels + 15) // 16) * 16
# 当 in_channels=9 时: ((9 + 15) // 16) * 16 = 16
self.linear = PadLinear(padded_in_channels, self.units, in_channels)

class PadLinear(nn.Linear):
    def __init__(self, in_features_padded, out_features,          in_features_orig, bias=False):
        self.in_features_orig = in_features_orig
        super().__init__(in_features_padded, out_features, bias=bias)
        self._register_load_state_dict_pre_hook(self._convert_weight_hook)
    
    def reset_parameters(self):
        bound = 1.0 / (self.in_features_orig ** 0.5)
        with torch.no_grad():
            self.weight[:, :self.in_features_orig].uniform_(-bound, bound)
            self.weight[:, self.in_features_orig:].zero_()
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def _save_to_state_dict(self, destination, prefix, keep_vars=False):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        active = self.weight[:, :self.in_features_orig]
        destination[prefix + 'weight'] = (active if keep_vars else active.detach()).contiguous()
    
    def _convert_weight_hook(self, state_dict, prefix, ...):
        key = prefix + 'weight'
        if key in state_dict:
            w = state_dict[key]
            if w.shape == (self.out_features, self.in_features_orig):
                new_w = torch.zeros((self.out_features, self.in_features), dtype=w.dtype, device=w.device)
                new_w[:, :self.in_features_orig] = w
                state_dict[key] = new_w

```
在 PFNLayer 的 forward 中：
```python
def forward(self, inputs):
    if self.padded_in_channels > self.in_channels:
        inputs = F.pad(inputs, (0, self.padded_in_channels - self.in_channels))
    x = self.linear(inputs)
```

**关键收益**
- 60 倍加速：单层 Linear 耗时从 12ms 降至 0.2ms
- 零精度损失：数学等价，输出结果完全一致
- Checkpoint 兼容：保存/加载钩子确保与原始模型权重互通，无需重新训练
- RNG 一致性：参数初始化消耗相同的随机数序列，下游层初始化不受影响
- 最小侵入：仅需替换 nn.Linear 为 PadLinear，并在 forward 中添加 F.pad

**适用条件**
- NPU 硬件要求矩阵维度 16 对齐
- in_channels 不是 16 的整数倍时收益显著
- 当 in_channels 已经是 16 的倍数时，padded_in_channels == in_channels，不引入额外开销

### 案例 3.8：bevpoolV3算子替换优化bevpoolV2
> **严重度：🟡 P1 重要** | **预估收益：60倍**（实测单层 Linear 耗时从 12ms 降至 0.2ms）

**问题代码**：
```python
import torch, torch_npu
from mx_driving import bev_pool_v2
depth = torch.rand(2, 1, 8, 256, 256).npu()
feat = torch.rand(2, 1, 256, 256, 64).npu()
feat.requires_grad_()
ranks_depth = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_feat = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_bev = torch.tensor([0, 1], dtype=torch.int32).npu()
bev_feat_shape = [2, 8, 256, 256, 64]
interval_starts = torch.tensor([0], dtype=torch.int32).npu()
interval_lengths = torch.tensor([2], dtype=torch.int32).npu()
bev_pooled_feat = bev_pool_v2(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_feat_shape, interval_starts, interval_lengths)
bev_pooled_feat.backward(torch.ones_like(bev_pooled_feat))
```

**bev_pool_v3优化点**：
- 避免使用sort来进行bev格子的排序，从而避免了相机特征和深度（v2）的重排序（在Ascend平台上不亲和，且收益不大）。
- 避免计算interval_starts和interval_lengths，使用了原子加的方式并行处理一个bev格子的数据，当输出空间固定时，性能提升会随特征数（n_ranks）的增加而增加；另一方面，当输出空间过大（B*D*H*W*C数量级在1e8）时，性能的提升并不明显。

**修复方案：**
```python
import torch, torch_npu
from mx_driving import bev_pool_v3
depth = torch.rand(2, 1, 8, 256, 256).npu()
feat = torch.rand(2, 1, 256, 256, 64).npu()
feat.requires_grad_()
depth.requires_grad_()
ranks_depth = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_feat = torch.tensor([0, 1], dtype=torch.int32).npu()
ranks_bev = torch.tensor([0, 1], dtype=torch.int32).npu()
bev_feat_shape = [2, 8, 256, 256, 64]
bev_pooled_feat = bev_pool_v3(depth, feat, ranks_depth, ranks_feat, ranks_bev, bev_feat_shape)
bev_pooled_feat.backward(torch.ones_like(bev_pooled_feat))
```
**建议：**
替换bev_pool_v2时，应该关注bev_pool_v2调用前的计算部分，一般叫voxel_pooling_prepare_v2函数，保留ranks_feat，ranks_depth，ranks_bev计算部分，去除之后的排序，interval_lengths和interval_starts的相关计算。

---

## 四、CPU 端低效算法

> 数据加载和预处理在 CPU 端执行，其效率直接影响 DataLoader 能否及时为 NPU 供数据。

### 案例 4.1：`shapely` 逐点循环 vs 向量化

> **严重度：🔴 P0 关键** | **预估收益：10-15%**（1.27s/样本 → 0.1-0.3s，快 50x）

**问题代码**：
```python
# 反模式：逐点循环，每点一次 FFI 调用
for x, y in points:
    if valid_zone.contains(Point(x, y)):
        mask.append(True)
```

**根因**：
- 每点一次 Python → C FFI 调用 + 一次 `Point` 对象创建
- N 个点 = N 次 FFI 往返

**性能影响**：
- 实测慢 10~50 倍

**修复方案**：
```python
# 向量化调用，1 次批量调用
mask = np.asarray(shapely.covers(valid_zone, pts), dtype=bool)
```

---

### 案例 4.2：重复文件读取无缓存

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（消除重复 IO + JSON 解析）

**问题代码**：
```python
# 反模式：每次调用都读取磁盘 + JSON 解析
mask_data = load_json(mask_file)
```

**根因**：
- mask 文件是静态文件，训练期间不修改
- 同一辆车的多帧、多相机会反复读取同一个 mask 文件
- 无缓存 → 重复 IO + JSON 解析

**修复方案**：
```python
@functools.lru_cache(maxsize=64)
def _cached_load_mask_json(mask_file):
    return load_json(mask_file)
```

---

### 案例 4.3：`FileNotFoundError` 异常路径开销

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（消除 4158 次异常处理）

**问题代码**：
```python
# 反模式：直接尝试读取，依赖异常处理
try:
    data = load_json(file_path)
except FileNotFoundError:
    data = None
```

**根因**：
- Python 异常路径开销大
- 4158 次 FileNotFoundError → 大量异常处理开销

**修复方案**：
```python
# 预检文件存在性
if not file_path.is_file():
    return False, None
data = load_json(file_path)
```

---

### 案例 4.4：函数内部重复 `import`

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（import 有缓存，开销小）

**问题代码**：
```python
# 反模式：每次函数调用都重复 import
def clip_valid_centerline(...):
    import shapely  # 每次调用都执行 import 逻辑
    ...
```

**修复方案**：
```python
# 文件顶部导入一次
import shapely

def clip_valid_centerline(...):
    ...
```

---

### 案例 4.5：Python `while` 循环处理可向量化的逻辑

> **严重度：🟡 P1 重要** | **预估收益：2-5%**（Python 循环 → numpy 向量化）

**问题代码**：
```python
# 反模式：while 循环检测 mask 中连续 True 段
def find_valid_runs(mask, min_len=2):
    runs = []
    i = 0
    while i < len(mask):
        if mask[i]:
            start = i
            while i < len(mask) and mask[i]:
                i += 1
            if i - start >= min_len:
                runs.append((start, i))
        else:
            i += 1
    return runs
```

**修复方案**：
```python
# numpy diff 向量化检测连续段边缘
def find_valid_runs(mask, min_len=2):
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    return [
        (start, end)
        for start, end in zip(starts, ends)
        if end - start >= min_len
    ]
```

---

## 五、非连续 Tensor 与隐式数据拷贝

> NPU 上对非连续 tensor 的操作会插入多余的转换算子，这是 GPU 代码迁移到 NPU 时常见的性能陷阱。

### 案例 5.1：`permute()` 后立即 `view()` 触发隐式 `contiguous()`

> **严重度：🟡 P1 重要** | **预估收益：2-5%**（NPU 额外插入转换算子）

**问题代码**：
```python
# 反模式：permute 后立即 view
x = x.permute(0, 2, 1, 3)  # 非连续
x = x.view(B, N, -1)       # 隐式 contiguous() → 数据拷贝
```

**根因**：
- `permute` 改变 stride 但不移动数据 → 非连续
- `view` 要求连续内存 → 隐式 `contiguous()` → 数据拷贝
- NPU 上额外插入转换算子

**修复方案**：
```python
# 方案1：显式 contiguous
x = x.permute(0, 2, 1, 3).contiguous()
x = x.view(B, N, -1)

# 方案2：使用 reshape（内部处理连续性）
x = x.reshape(B, N, -1)
```

---

### 案例 5.2：频繁冗余 `contiguous()` 调用

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（检查开销为主）

**问题代码**：
```python
# 反模式：每次操作后都 contiguous
x = x.contiguous().permute(0, 2, 1, 3).contiguous()
x = x.contiguous().view(B, N, -1).contiguous()
```

**根因**：
- 不必要的 `contiguous()` 调用引入额外的数据拷贝
- 如果 tensor 已经是连续的，`contiguous()` 是 no-op，但仍有检查开销

**修复方案**：
```python
# 只在必要时 contiguous
x = x.permute(0, 2, 1, 3)
if not x.is_contiguous():
    x = x.contiguous()
```

---

### 案例 5.3：推理循环内的冗余计算（循环不变量未外提）

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（Helios 推理实测：零风险边际优化，叠加可观）

**问题代码**：
```python
for step in range(50):
    x = x.to(device)                # 冗余：x 已在目标设备
    x = x.to(torch.float16)         # 冗余：dtype 已正确
    x_flat = x.reshape(B*V, L, D)   # 冗余：形状不变，每次重新分配+重排
    ...
# profiling 钩子常开：每个算子前后记录时间/内存，干扰调度
```

**根因**：
- 循环不变量（形状不变的 reshape、已在目标 device/dtype 的 `.to()`、常开的 profiling 钩子）每次迭代重复执行
- `.to()` 在无需转换时是 no-op，但参数解析/设备检查的函数调用开销在紧密循环中累积；reshape 即使形状相同也可能重新分配内存并复制重排数据

**修复方案**：
```python
# 循环外一次性保证 device/dtype，不变 reshape 外提
if x.device != device: x = x.to(device)
if x.dtype != torch.float16: x = x.to(torch.float16)
x_flat = x.reshape(B*V, L, D)
ENABLE_PROFILING = False            # profiling 默认关闭、按需开启
for step in range(50):
    x = model(x_flat)
```

**适用性**：层数 × 步数基数大的推理/训练收益更明显；改动零风险、易审查回退，多个边际优化叠加可观。

---

## 六、小 Tensor + 高 Kernel Launch 开销

> NPU 的 Kernel Launch 开销比 GPU 更显著，对小 tensor 的频繁操作会导致严重的性能问题。

### 案例 6.1：`nn.Sequential` 对小 tensor 逐个调用子模块

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（Sequential 热点 1.2s）

**问题代码**：
```python
# 反模式：Sequential 包含多个子模块，对小 tensor 逐个调用
refinement = nn.Sequential(
    nn.LayerNorm(dim),
    nn.Linear(dim, dim),
    nn.GELU(),
    nn.Linear(dim, dim),
    nn.LayerNorm(dim),
    nn.Linear(dim, out_dim),
)
# 对小 tensor 调用 → 每个子模块一次 Kernel Launch
output = refinement(small_tensor)  # 6 次 Kernel Launch
```

**根因**：
- 小 tensor + 高 Kernel Launch 开销
- Stream Sync 等待
- LayerNorm 归约 inefficiency
- 串行分支执行

**性能影响**：
- 1.2s 的 Sequential 热点中，大量时间花在 Kernel Launch 和同步等待上

**修复方案**：
```python
# 方案1（推荐）：分支首层融合 — 将前几个子模块融合为单个算子
# 将 LayerNorm + Linear + GELU 融合为单个 fused 算子
class FusedRefinement(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        # 合并两个 Linear 层 + 中间激活为一次调用
        self.fc1 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        # 减少中间 kernel launch：norm → fused(fc1+act+fc2) → norm
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))  # 3个子模块尝试融合
        return self.norm(x)

# 方案2：使用 RMSNorm 替代 LayerNorm（NPU 上更高效，无均值计算）
from apex.normalization import FusedRMSNorm  # 或 NPU 专用实现
refinement = nn.Sequential(
    FusedRMSNorm(dim),
    nn.Linear(dim, dim),
    nn.GELU(),
    nn.Linear(dim, out_dim),
)

# 方案3：手动融合多个 Linear 层（如果维度允许）
# 将 Linear(dim, dim) + Linear(dim, dim) 合并为 Linear(dim, dim)
# 通过矩阵拼接减少 kernel launch 次数
```

---

### 案例 6.2：`forward` 中大量 `torch.npu.synchronize()` 埋点

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（14 次同步打断异步流水线）

**问题代码**：
```python
# 反模式：forward 内大量同步埋点
def forward(self, x):
    torch.npu.synchronize(); t0 = time.time()
    x = self.layer1(x)
    torch.npu.synchronize(); t1 = time.time()
    x = self.layer2(x)
    torch.npu.synchronize(); t2 = time.time()
    # ... 7 个子模块 × 2 = 14 次同步
```

**根因**：
- 每次 `torch.npu.synchronize()` 阻塞等待 NPU 完成所有计算
- 14 次同步彻底打断了 NPU 的异步流水线
- 完全无法 overlap 计算和数据搬运

**修复方案**：
```python
# 移除所有同步埋点，只在需要时使用 profiling 工具
def forward(self, x):
    x = self.layer1(x)
    x = self.layer2(x)
    return x
```

---

### 案例 6.3：for 循环内逐次 D2H + H2D（reshape 场景）

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（80 次 D2H/H2D 完全阻塞流水线）

**问题代码**：
```python
# 反模式：for 循环内逐次 D2H/H2D，共 80 次
for i in range(N):
    data_cpu = tensor[i].cpu()        # D2H
    processed = some_op(data_cpu)
    tensor[i] = processed.to('npu')   # H2D
```

**根因**：
- for 循环 × D2H/H2D → N×2 次设备同步
- 80 次 D2H/H2D → 完全阻塞 NPU 流水线

**修复方案**：
```python
# 方案：一次性批量 D2H，处理完再批量 H2D
data_cpu = tensor.cpu()            # 1 次 D2H
processed = batch_op(data_cpu)
tensor[:] = processed.to('npu')    # 1 次 H2D
```

---

## 七、数据流水线代码问题

> 数据加载代码在 CPU 端执行，其效率直接决定 NPU 是否能持续满载。

### 案例 7.1：`np.where` 全量扫描导致 DataLoader 阻塞

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（同案例 3.3）

（详见案例 3.3）

### 案例 7.2：静态文件重复读取无缓存

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（同案例 4.2）

（详见案例 4.2）

### 案例 7.3：`FileNotFoundError` 异常路径开销

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（同案例 4.3）

（详见案例 4.3）

### 案例 7.4：多类型分支处理 `z` 坐标

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（代码简洁性为主）

**问题代码**：
```python
# 反模式：多分支类型判断
zs = centerline["z"]
if isinstance(zs, (list, tuple)):
    seg["z"] = list(zs[start:end])
else:
    seg["z"] = zs[start:end].tolist() if hasattr(zs, "tolist") else list(zs[start:end])
```

**修复方案**：
```python
# 统一 numpy 处理，去掉四分支判断
zs_arr = np.atleast_1d(np.asarray(centerline["z"], dtype=np.float64))
if zs_arr.size == 1 and n > 1:
    zs_arr = np.full(n, float(zs_arr[0]))
seg["z"] = zs_arr[start:end].tolist()
```

---

### 案例 7.5：DataLoader worker 慢处理 + round-robin 顺序消费阻塞 → 周期性冲高

> **严重度：🔴 P0 关键** | **预估收益：10-15%**（消除周期性 15-22s 冲高）

**问题现象**：
- 训练步耗时严格每 `num_workers` 步冲高一次（num_workers=4 → 4步周期，=6 → 6步，=8 → 8步）
- 与 `prefetch_factor`、`batch_size`、SHM 开关、H2D 放置位置**均无关**

**根因（PyTorch DataLoader 固有机制）**：
```
DataLoader 主进程按 round-robin 分发 batch 索引给 N 个 worker：
  idx_0 → W_0, idx_1 → W_1, idx_2 → W_2, idx_3 → W_3,
  idx_4 → W_0, idx_5 → W_1, ...

主进程必须按分发顺序（FIFO）从 result_queue 取结果。
即使 W_1/W_2/W_3 已完成，若 W_0 慢，主进程必须等 W_0。
→ 慢 worker 每隔 num_workers 步阻塞一次主进程
```

**相关慢 worker 源代码点**：

| 函数 | 单样本耗时 | 文件位置 |
|------|-----------|---------|
| `MultiScaleDepthMapGeneratorA` | 4.45s | `dataset_module/` 下深度图生成 |
| `GetLDLabels` | 1.90s | `data_loading.py` 标签 JSON 读取 |
| `MultiScaleDepthMapGeneratorB` | 1.39s | `dataset_module/` 下深度图生成 |

**性能影响**：
- 简单 batch 处理 ~6-8s，复杂 batch ~15-20s
- 每次慢 worker 阻塞导致 step 耗时冲高到 15-22s
- 周期性严格 = num_workers

**修复方案**：
```python
# 方案 A（短期）：增加 num_workers，拉长周期
# workers_per_gpu: 4 → 8，周期从 4步 → 8步

# 方案 B（短期）：增大 prefetch_factor，稀释单次冲高幅度
# prefetch_factor: 2 → 4~8，但不能消除周期性

# 方案 C（治本）：优化慢 worker 函数，使所有 worker 处理速度均匀
# - DepthMapGeneratorA: 4.45s → < 2s（numba/numpy向量化/预缓存mask）
# - GetLDLabels: 1.90s → < 0.5s（预计算 & 缓存，见案例 4.2）
# - DepthMapGeneratorB: 1.39s → < 0.5s
# 当所有 worker 单样本处理 < 4s → 无慢 worker → 周期性彻底消失
```

---

### 案例 7.6：`filter_process` 中 `shapely` Point 批量构造缺失 → 复杂数据下耗时暴涨

> **严重度：🔴 P0 关键** | **预估收益：8-10%**（1.76s → 0.2-0.4s，快 4-8x）

**问题现象**：
- 训练 100~200 步区间出现冲高
- `filter_process` 平均 1.764s，最慢 2.858s
- 与 `lanes × centerlines` 数据规模强相关（lanes≈400+、centerlines≈55+ 时达 1.4-1.7s）

**问题代码（两处）**：

```python
# 反模式 1：process_geometry.py:152-196
# 逐点构造 Point + contains()
for i in range(len(centerline["x"])):
    if valid_zone.contains(Point(centerline["x"][i], centerline["y"][i])):
        ...
# 8000 个 Point 构造 + contains() × 40μs ≈ 388ms → 实际 1.27s（循环开销叠加）

# 反模式 2：road_geometry_utils.py:3494, 3518
# list comprehension 逐个构造 Point 对象
point_geoms = [Point(p["x"], p["y"]) for p in points]       # lane type A
point_geoms = [Point(x, y) for x, y in zip(xs, ys)]         # lane type B
# 400 条 lane × 20 点/lane = 8000 个 Point 对象分配 → 300-500ms
```

**根因**：
- 每次 `Point(x, y)` 分配一个 Python 对象 + 调用 Shapely C API
- `valid_zone.contains()` 每次独立调用，无空间索引预处理
- 复杂数据（400+ lanes）下耗时线性增长

**修复方案**：
```python
# 方案 1：shapely.points() 批量构造 + prepared.prep 空间索引
from shapely import prepared, points as shapely_points

# 批量构造 Point（比 list comp 快 50-100x）
xs = np.asarray(centerline["x"], dtype=np.float64)
ys = np.asarray(centerline["y"], dtype=np.float64)
pts = shapely_points(np.column_stack([xs, ys]))

# 预计算空间索引（让每次 contains 快 10-30x）
prep_zone = prepared.prep(valid_zone)
mask = np.asarray([prep_zone.contains(p) for p in pts], dtype=bool)

# 方案 2：fix_lane_intersection_info 同样改造
# road_geometry_utils.py:3494, 3518
_coords = np.asarray([[p["x"], p["y"]] for p in points], dtype=np.float64)
point_geoms = _shapely.points(_coords)  # 向量化批量构造
```

**预期效果**：

| 阶段 | 优化前 | 优化后 | 提速 |
|------|--------|--------|------|
| `process_roundabout_info` | 1.268s | ~0.1-0.3s | 4-12x |
| `fix_lane_intersection_info` | 0.496s | ~0.1s | 3-5x |
| **total** | **1.764s** | **~0.2-0.4s** | **4-8x** |

---

### 案例 7.7：STRtree 构建了但未使用 — 逐点逐多边形线性扫描

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（O(L×P×I) → O((L×P+I)log I)）

**问题代码**：
```python
# 反模式：构建了 STRtree，但查询时仍用双重循环
tree = STRtree(intersection_polygons)  # ← 构建了但没用！

for lane_a in lane_info_a:
    points = lane_a["points"]
    for point in points:
        point_obj = Point(point["x"], point["y"])       # 逐点构造 Point
        for polygon in intersection_polygons:            # ← 线性扫描，没用 STRtree！
            if polygon.contains(point_obj):
                is_in_intersection_count += 1
                break

# lane type B 同理
for i in range(len(lane_b["x"])):
    point_obj = Point(lane_b["x"][i], lane_b["y"][i])
    for polygon in intersection_polygons:                # ← 线性扫描
        if polygon.contains(point_obj):
            ...
```

**根因**：
- `STRtree` 提供 O((k+n) log k) 空间索引查询，但代码中构建了却未调用 `tree.query()`
- 退化为 O(L × P × I) 线性扫描（L=lanes, P=points/lane, I=intersections）

**修复方案**：
```python
# 使用 STRtree.query() 批量查询
from shapely import points as shapely_points

for lane_a in lane_info_a:
    coords = np.asarray([[p["x"], p["y"]] for p in points], dtype=np.float64)
    pts = shapely_points(coords)              # 批量构造 Point
    hits = tree.query(pts)                    # O((k+n) log k) 空间索引查询
    is_in_intersection_count = len(set(hits)) # 去重计数
```

---

### 案例 7.8：`poly.project(Point(point))` 列表推导 — 逐点 FFI 调用（×3 处）

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（3 处重复模式，逐点 → 向量化）

**问题代码**：
```python
# 反模式：list comp 逐点调用 .project() — 3 处重复模式
simplify_poly_distance = [
    poly.project(Point(point))               # 每个 point 构造 Point 对象 + FFI 调用
    for point in simplify_poly.coords[1:-1]
]
```

**根因**：
- 每个 `Point(point)` 分配 Python 对象 + Shapely C API 调用
- `poly.project()` 每次独立 FFI 调用
- 该模式在 `map_loading.py` 中出现 **3 次**（lane/centerline/mapformer_lane 各一次）

**修复方案**：
```python
# 方案：使用 shapely.project() 向量化（Shapely 2.0+）
import shapely
coords = np.asarray(simplify_poly.coords[1:-1])
pts = shapely.points(coords)
simplify_poly_distance = shapely.project(poly, pts)  # 向量化，1 次调用
```

---

### 案例 7.9：`for shift_i: np.roll()` — O(N²) 多边形旋转枚举（×3 处）

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（3 处重复，O(N²) → O(N) 零拷贝）

**问题代码**：
```python
# 反模式：循环内 np.roll 生成所有旋转偏移 — O(N²)
for shift_i in range(len(sampled_points)):
    shift_sampled_points = np.roll(sampled_points, shift_i, axis=0)
    shift_sampled_points = np.concatenate(
        [shift_sampled_points, shift_sampled_points[0:1]], axis=0
    )
    shift_pivot_polys.append(shift_sampled_points)
```

**根因**：
- N 个点的多边形 → N 次 `np.roll()` + N 次 `np.concatenate()`
- 每次 `np.roll` 拷贝整个数组 → O(N²) 内存拷贝
- 该模式在 `map_loading.py` 中出现 **3 次**

**修复方案**：
```python
# 方案：使用 stride_tricks 或 tile + slice 一次性生成
n = len(sampled_points)
tiled = np.tile(sampled_points, (2, 1))           # 拼接两份
# 使用 stride_tricks 生成所有 N 个偏移的视图（零拷贝）
from numpy.lib.stride_tricks import as_strided
shape = (n, n + 1, 2)
strides = (tiled.strides[0], tiled.strides[0], tiled.strides[1])
shift_pivot_polys = as_strided(tiled, shape=shape, strides=strides)
```

---

### 案例 7.10：`boundary.interpolate(distance)` 列表推导 — 逐距离 FFI 调用

> **严重度：🟡 P1 重要** | **预估收益：2-3%**（多处出现，逐距离 → 向量化）

**问题代码**：
```python
# 反模式：list comp 逐距离调用 .interpolate()
uniform_points = np.array(
    [list(boundary_poly.interpolate(distance).coords) for distance in distances]
).reshape(-1, 2)

# 同样模式出现在 ego_poly 和 boundary_poly 的重采样中（3 处）
ego_uniform = np.array(
    [list(ego_poly.interpolate(distance).coords) for distance in distances]
).reshape(-1, 2)
```

**根因**：
- 每个 `distance` 值调用一次 `.interpolate()` → FFI 调用
- 每次 `.coords` 返回 tuple → `list()` 转换
- N 个采样点 = N 次 FFI + N 次 list 构造

**修复方案**：
```python
# 方案：使用 shapely.line_interpolate_point() 向量化（Shapely 2.0+）
import shapely
pts = shapely.line_interpolate_point(boundary_poly, distances)  # 向量化
uniform_points = shapely.get_coordinates(pts)                    # 批量提取坐标
```

---

### 案例 7.11：`line.buffer()` + O(n²) IoU 矩阵 — 双重循环几何运算

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（5000-80000 次几何运算 → STRtree 预过滤）

**问题代码**：
```python
# 反模式：O(n²) 双重循环计算 IoU 矩阵
for i in range(num_lines):
    buf_i = buffers[i]
    for j in range(i + 1, num_lines):
        buf_j = buffers[j]
        inter_area = buf_i.intersection(buf_j).area   # 几何交集
        union_area = buf_i.union(buf_j).area           # 几何并集
        iou = inter_area / union_area
        iou_matrix[i, j] = iou
```

**根因**：
- N 条线 → N(N-1)/2 对 `intersection()` + `union()` 调用
- 每次调用涉及复杂几何运算（多边形裁剪）
- num_lines ≈ 100-400 → 5000-80000 次几何运算

**修复方案**：
```python
# 方案1：使用 STRtree 预过滤，只对可能有交集的对计算 IoU
tree = STRtree(buffers)
for i, buf_i in enumerate(buffers):
    candidates = tree.query(buf_i)
    for j in candidates:
        if j <= i:
            continue
        # 只对候选对计算精确 IoU

# 方案2：使用预计算面积避免 union
# area(intersection) = area(A) + area(B) - area(union)
# 所以 IoU = inter / (area_A + area_B - inter)
# 预计算所有 buffer 面积，减少 union 调用
```

---

### 案例 7.12：SD map 逐节点/逐链路 contains + distance — 未向量化

> **严重度：🟡 P1 重要** | **预估收益：2-3%**（逐节点 → 批量构造 + 向量化）

**问题代码**：
```python
# 反模式 1：逐节点 contains
for sd_map_node in sd_map_node_list:
    point = Point(sd_map_node["sd_node_geometry"])   # 逐节点构造 Point
    if bbox.contains(point):                          # 逐节点 contains
        clipped_nodes.append(point)

# 反模式 2：逐链路 distance
for idx, sd_map_link in enumerate(sd_map_link_list):
    dis = min([
        ori_point.distance(clipped_link)              # 逐链路 distance
        for clipped_link in sd_map_link["clipped_links"]
    ])

# 反模式 3：逐中心线 distance
for centerline_info in centerline_infos:
    polyline = LineString(centerline_info.points[:, :2])
    if ori_point.distance(polyline) > 16:             # 逐线 distance
        continue
```

**修复方案**：
```python
# 方案：批量构造 + 向量化 contains/distance
# 节点过滤
node_coords = np.asarray([n["sd_node_geometry"] for n in sd_map_node_list])
node_pts = shapely.points(node_coords)
mask = shapely.contains(bbox, node_pts)               # 向量化 contains

# 链路距离
polylines = [LineString(info.points[:, :2]) for info in centerline_infos]
distances = np.asarray([ori_point.distance(pl) for pl in polylines])
valid_mask = distances <= 16                           # 向量化过滤
```

---

### 案例 7.13：`[g for g in geoms if g.intersects(poly)]` — 线性扫描替代 STRtree

> **严重度：🟡 P1 重要** | **预估收益：2-3%**（O(C×G) → O((C+G)log G)）

**问题代码**：
```python
# 反模式：逐簇线性扫描所有几何体
for cluster_poly in clusters:
    members = [g for g in geoms if g.intersects(cluster_poly)]  # O(G) 线性扫描
    if not members:
        continue
    u = unary_union(members)
```

**根因**：
- C 个簇 × G 个几何体 = O(C×G) 次 `intersects()` 调用
- 没有使用空间索引预过滤

**修复方案**：
```python
# 方案：使用 STRtree 预过滤
tree = STRtree(geoms)
for cluster_poly in clusters:
    candidate_indices = tree.query(cluster_poly)      # O(log G) 空间索引
    members = [geoms[i] for i in candidate_indices
               if geoms[i].intersects(cluster_poly)]  # 只对候选精确检查
```

---

### 案例 7.14：`boundary.contains(Point(x, y))` 逐坐标循环 — 未向量化

> **严重度：🟡 P1 重要** | **预估收益：1-2%**（逐坐标 → 批量 contains）

**问题代码**：
```python
# 反模式：逐坐标构造 Point 并检查 contains
for i in idxs:
    x, y = ego_traj_array[i, 0], ego_traj_array[i, 1]
    if not boundary.contains(Point(x, y)):   # 每次构造 Point + contains
        continue
```

**修复方案**：
```python
# 方案：批量构造 + 向量化 contains
pts = shapely.points(ego_traj_array[idxs, :2])
mask = shapely.contains(boundary, pts)        # 1 次向量化调用
valid_indices = idxs[mask]
```

---

### 案例 7.15：`copy.deepcopy()` 在数据加载热路径中

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（deepcopy → .copy()，5-6 个相机/帧）

**问题代码**：
```python
# 反模式：对 numpy 数组使用 copy.deepcopy()
post_cam_intrinsic = copy.deepcopy(cam_intrinsic)  # 每个相机一次 deepcopy
post_cam_intrinsic[0][2] = cam_intrinsic[0][2] + w_padding

# 在循环中多次调用
for param in crop_and_resize_params:
    post_cam_intrinsic = copy.deepcopy(cam_intrinsic)  # 每次循环一次 deepcopy
```

**根因**：
- `copy.deepcopy()` 对 numpy 数组极其昂贵（递归遍历 + Python 对象重建）
- 5-6 个相机 × 每帧调用 = 5-6 次 deepcopy/样本
- numpy 数组只需浅拷贝即可

**修复方案**：
```python
# 方案：numpy 数组使用 .copy() 或 np.array()
post_cam_intrinsic = cam_intrinsic.copy()     # 快速浅拷贝
post_cam_intrinsic[0][2] += w_padding

# 或
post_cam_intrinsic = np.array(cam_intrinsic)  # 新数组，不影响原始
```

---

### 案例 7.16：手动 `for i in range` 构建坐标数组

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（代码简洁性为主）

**问题代码**：
```python
# 反模式：手动 for 循环 + 索引构建坐标数组
line1_simple_points = LineString(
    np.array([[line1["x"][i], line1["y"][i]] for i in range(len(line1["x"]))])
)
line2_simple_points = LineString(
    np.array([[line2["x"][i], line2["y"][i]] for i in range(len(line2["x"]))])
)
```

**修复方案**：
```python
# 方案：numpy 向量化
line1_simple_points = LineString(
    np.column_stack([line1["x"], line1["y"]])
)
line2_simple_points = LineString(
    np.column_stack([line2["x"], line2["y"]])
)
```

---

### 案例 7.17：`__getitem__` 返回 PIL 图像 / Python 对象 — 跨进程序列化开销

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（消除序列化/反序列化 CPU 开销）

**问题代码**：
```python
# 反模式：__getitem__ 返回 PIL 图像
def __getitem__(self, idx):
    img = Image.open(self.file_list[idx])  # PIL 图像
    label = self.labels[idx]
    # PIL 图像需要 cross-process pickle 序列化到主进程
    return img, label

# 反模式：返回 dict 含 Python list / str 等复杂对象
def __getitem__(self, idx):
    return {
        "image": Image.open(self.files[idx]),
        "metadata": {"scene_id": self.scenes[idx], "tokens": self.tokens[idx]},
        "boxes": [[x1, y1, x2, y2] for x1, y1, x2, y2 in self.boxes[idx]],
    }
```

**根因**：
- `num_workers > 0` 时，worker 是独立进程，返回值必须通过 **multiprocessing pickle 序列化** 传回主进程
- PIL Image 序列化 = 编码原始像素 + pickle dump → 开销极大（MB 级图像每次 ~5-20ms）
- 复杂 dict / list / str 的 pickle 开销远高于纯 tensor
- GPU 上此开销被掩盖，NPU 上 ARM CPU 序列化性能更弱，开销更显著

**修复方案**：
```python
def __getitem__(self, idx):
    # 在 worker 内完成所有转换，只返回 tensor
    img = Image.open(self.file_list[idx])
    img_tensor = self.transform(img)          # 在 worker 内做 transform
    # 返回纯 tensor，序列化开销极小
    return img_tensor, torch.tensor(label)
```

**最佳实践**：
- `__getitem__` 只返回 tensor 或 numpy 数组
- 所有 transform / augment 在 worker 内完成
- 避免返回 PIL Image、Python str、list 等需要深度序列化的对象

---

### 案例 7.18：GPU 训练时未使用 `pin_memory=True` — 额外内存拷贝

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（消除每次 batch 的 CPU→GPU 阻塞拷贝）

**问题代码**：
```python
# 反模式：DataLoader 未开启 pin_memory
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=8,
    # pin_memory 默认为 False！
)

# 训练循环
for batch in loader:
    batch = batch.to('npu:0')  # 每次从普通内存拷贝到设备，阻塞
```

**根因**：
- 未开启 `pin_memory` 时，CPU→设备传输需要先 alloc pinned buffer → 拷贝到 pinned buffer → DMA 到设备 → 释放
- 开启 `pin_memory` 后，DataLoader 直接使用 pinned memory，省去中间拷贝步骤
- 配合 `non_blocking=True` 可实现异步传输，进一步与计算 overlap

**修复方案**：
```python
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=8,
    pin_memory=True,         # 开启 pinned memory
)

for batch in loader:
    batch = batch.to('npu:0', non_blocking=True)  # 异步传输
```

**注意**：`pin_memory=True` 仅在 `num_workers > 0` 时生效。`num_workers=0` 时 DataLoader 在主进程内运行，pinned memory 无效。

---

### 案例 7.19：自定义 `collate_fn` 中的重操作 — 主进程串行瓶颈

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（collate 在主进程串行执行，阻塞所有 worker）

**问题代码**：
```python
# 反模式：collate_fn 中做复杂后处理
def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch])

    # 主进程中做复杂几何运算！
    labels = []
    for item in batch:
        polygons = [Polygon(p) for p in item["polygons"]]     # 逐个构造
        merged = unary_union(polygons)                         # 复杂几何合并
        labels.append(merged)

    # 主进程中做图像 resize！
    images = F.interpolate(images, size=(512, 512))            # 图像缩放

    return images, labels

loader = DataLoader(dataset, batch_size=8, num_workers=4, collate_fn=collate_fn)
```

**根因**：
- `collate_fn` 在 **主进程** 中串行执行，是 DataLoader 的单点瓶颈
- 主进程必须等 `collate_fn` 完成后才能将 batch 送到设备
- 复杂运算（几何操作、图像 resize、JSON 解析等）放在 collate 中 → 主进程成为瓶颈
- `num_workers` 再多也无法缓解，因为 collate 是串行的

**修复方案**：
```python
# 方案1：将复杂操作移到 __getitem__（worker 中并行执行）
def __getitem__(self, idx):
    # 在 worker 中完成所有预处理
    polygons = [Polygon(p) for p in self.data[idx]["polygons"]]
    merged = unary_union(polygons)
    return self.data[idx]["image"], merged

def collate_fn(batch):
    # collate 只做 tensor stack，极简
    images = torch.stack([item[0] for item in batch])
    return images, [item[1] for item in batch]

# 方案2：如果必须在主进程处理，使用自定义 batch sampler 绕过 collate
```

---

### 案例 7.20：`num_workers=0` 单进程数据加载 — GPU 等待 CPU

> **严重度：🔴 P0 关键** | **预估收益：10-20%**（彻底消除数据加载阻塞）

**问题代码**：
```python
# 反模式：单进程加载数据
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=0,    # 默认值！主进程内加载数据
)
```

**根因**：
- `num_workers=0` 时，所有数据加载和预处理在 **主进程** 中串行执行
- 主进程既要加载数据，又要执行前向/反向计算 → GPU 频繁等待 CPU
- NPU 上 ARM CPU 单核性能弱于 x86，此问题更严重
- 实测 `num_workers=0` → `num_workers=8` 训练速度提升 2-5 倍（取决于数据复杂度）

**修复方案**：
```python
# 推荐配置
loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=8,         # 根据 CPU 核心数设置（通常 4-16）
    pin_memory=True,
    prefetch_factor=2,     # num_workers > 0 时有效
    persistent_workers=True,  # 保持 worker 存活，避免每 epoch 重启开销
)
```

**注意事项**：
- `num_workers` 不是越大越好，过多会导致上下文切换和内存膨胀
- 建议从 4 开始逐步增加，观察 GPU 利用率找到最优值
- 配合 `persistent_workers=True` 避免每个 epoch 重启 worker 的开销

---

### 案例 7.21：`Dataset.__init__` 加载全量数据 → fork 后内存膨胀（COW 陷阱）

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（消除 OOM 风险 + swap 导致的性能退化）

**问题代码**：
```python
# 反模式：__init__ 中加载全量数据到内存
class MyDataset(Dataset):
    def __init__(self, data_dir):
        # 加载 10GB 数据到 self.data
        self.data = np.load(os.path.join(data_dir, "all_data.npy"))
        self.labels = np.load(os.path.join(data_dir, "all_labels.npy"))

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# DataLoader 创建 8 个 worker
loader = DataLoader(dataset, num_workers=8)
# 8 workers × 10GB = 80GB 内存！(Linux fork COW 机制)
```

**根因**：
- Linux 下 `multiprocessing` 默认使用 `fork` 创建子进程
- `fork` 使用 Copy-on-Write（COW）：子进程初始共享父进程内存页
- 当 worker 进程中访问 `self.data[idx]` 时，如果触发 numpy 内部缓存或视图操作，可能 COW 复制整个内存页
- 即使没有完全复制，每个 worker 进程的内存碎片也会累积
- 实测 8 workers 下内存膨胀可达 3-8 倍

**修复方案**：
```python
# 方案 1（推荐）：__init__ 只加载索引，__getitem__ 按需读取
class MyDataset(Dataset):
    def __init__(self, data_dir):
        # 只加载文件路径列表，不加载数据本身
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "*.npy")))

    def __getitem__(self, idx):
        data = np.load(self.file_list[idx])  # 按需读取
        return data

# 方案 2：使用共享内存 (shared_memory)
# PyTorch 2.0+ 支持自动 shared memory 避免 COW

# 方案 3：使用 spawn 替代 fork
import multiprocessing as mp
mp.set_start_method('spawn')  # 避免 COW，但启动更慢
```

---

### 案例 7.22：每 epoch 重复预处理 — 无缓存的冗余 augment

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（消除每 epoch 的冗余计算）

**问题代码**：
```python
# 反模式：每次 __getitem__ 都做完整的预处理管道
def __getitem__(self, idx):
    # 每次都从磁盘读取原始文件
    raw = np.load(self.files[idx])

    # 每次做完整的预处理（包括可缓存的部分）
    normalized = self._expensive_normalize(raw)      # 确定性操作，结果不变
    augmented = self._random_augment(normalized)     # 随机增强，需要每次做

    return augmented
```

**根因**：
- 确定性预处理（normalize、resize 等）每次结果相同，重复计算浪费
- 当 dataset 很大且预处理复杂时，每 epoch 重复计算开销显著
- NPU 上 ARM CPU 性能较弱，此问题更突出

**修复方案**：
```python
# 方案 1：将确定性预处理结果预计算并缓存到磁盘
class MyDataset(Dataset):
    def __init__(self, data_dir, cache_dir):
        self.cache_dir = cache_dir
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "*.npy")))
        # 预计算确定性预处理
        self._preprocess_all()

    def _preprocess_all(self):
        for f in self.file_list:
            cache_path = os.path.join(self.cache_dir, os.path.basename(f))
            if not os.path.exists(cache_path):
                raw = np.load(f)
                processed = self._expensive_normalize(raw)
                np.save(cache_path, processed)

    def __getitem__(self, idx):
        cache_path = os.path.join(self.cache_dir, os.path.basename(self.file_list[idx]))
        processed = np.load(cache_path)             # 直接读缓存
        augmented = self._random_augment(processed)  # 只做随机增强
        return augmented

# 方案 2：内存级 LRU 缓存（适合小数据集）
@functools.lru_cache(maxsize=1024)
def _cached_load(file_path):
    return self._expensive_normalize(np.load(file_path))
```

---

### 案例 7.23：`__getitem__` 中 GIL 阻塞 — numpy 操作未释放 GIL

> **严重度：🟡 P1 重要** | **预估收益：2-5%**（多 worker 无法真正并行）

**问题代码**：
```python
# 反模式：__getitem__ 中使用未释放 GIL 的 numpy 操作
def __getitem__(self, idx):
    data = np.load(self.files[idx])

    # 这些 numpy 操作持有 GIL，多个 worker 线程无法真正并行
    # 即使 num_workers=8，实际上同一时刻只有 1 个 worker 在执行 CPU 计算
    result = np.fft.fft2(data)            # FFT 在某些 numpy 版本中持有 GIL
    result = np.linalg.svd(result)        # SVD 也可能持有 GIL
    result = np.convolve(data, kernel)    # 某些 numpy 版本

    return result
```

**根因**：
- CPython 的 GIL 确保同一时刻只有一个线程执行 Python 字节码
- 部分 numpy 操作（特别是 LAPACK 相关的）会释放 GIL，但并非所有版本都释放
- 如果 numpy 操作持有 GIL，多 worker 线程会退化为串行执行
- 在 NPU 上 ARM CPU 多核性能本应更强，但 GIL 阻塞导致多核优势丧失

**修复方案**：
```python
# 方案 1：确保使用释放 GIL 的 numpy 构建（通常 conda/mkl 版本会释放）
# 检查 numpy 是否链接了 MKL/OpenBLAS（会释放 GIL）
import numpy as np
np.show_config()  # 查看 BLAS/LAPACK 链接

# 方案 2：将 CPU 密集操作移到 C 扩展中，显式释放 GIL
# 方案 3：使用进程池（而非线程池）绕过 GIL
# DataLoader 的 num_workers 已经是多进程，所以通常不会受 GIL 影响
# 但如果 __getitem__ 中调用了某些持有 GIL 的 C 扩展，仍然会阻塞

# 方案 4（推荐）：将复杂预处理移到数据准备阶段，__getitem__ 只做简单索引读取
```

**注意**：DataLoader 的 `num_workers` 使用多进程（而非多线程），通常可以绕过 GIL。但如果 `__getitem__` 中调用了某些持有 GIL 的 C 扩展或 Python 代码，仍然可能在 worker 内部产生串行化。

---

### 案例 7.24：大量小文件逐文件读取 — IOPS 饱和

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（消除磁盘 IOPS 瓶颈）

**问题代码**：
```python
# 反模式：每次 __getitem__ 读取多个小文件
def __getitem__(self, idx):
    sample = self.samples[idx]
    # 每个样本读取 5-10 个小文件
    img = Image.open(sample["image_path"])           # 小文件 1
    depth = np.load(sample["depth_path"])             # 小文件 2
    lidar = np.fromfile(sample["lidar_path"])         # 小文件 3
    calibration = json.load(open(sample["calib_path"]))  # 小文件 4
    label = json.load(open(sample["label_path"]))     # 小文件 5
    mask = np.load(sample["mask_path"])               # 小文件 6
    # ...
```

**根因**：
- 每个样本 5-10 个小文件读取 → 每次读取一次 `open()` + `read()` + `close()`
- 大量小文件读取饱和磁盘 IOPS（特别是 HDD / NFS）
- 8 个 worker 并行读取 → IOPS 需求 × 8 → 更容易饱和
- 分布式文件系统（NFS/CephFS）延迟更高，问题更严重
- NPU 训练集群常使用网络存储，此问题比本地 SSD 更严重

**修复方案**：
```python
# 方案 1（推荐）：预处理阶段合并为少量大文件
# 使用 LMDB / HDF5 / TFRecord / WebDataset 格式
import lmdb

class MyDataset(Dataset):
    def __init__(self, lmdb_path):
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False)

    def __getitem__(self, idx):
        with self.env.begin() as txn:
            data = txn.get(f"sample_{idx}".encode())
        sample = pickle.loads(data)  # 一次读取，所有数据
        return sample["image"], sample["label"]

# 方案 2：预加载到共享内存
# 方案 3：使用 WebDataset 的 tar 格式，顺序读取大文件
```

---

### 案例 7.25：`transform` 中的 PIL → numpy → tensor 多次转换

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（减少中间转换开销）

**问题代码**：
```python
# 反模式：多次 PIL ↔ numpy ↔ tensor 转换
def __getitem__(self, idx):
    img = Image.open(self.files[idx])          # PIL
    img = np.array(img)                         # PIL → numpy
    img = Image.fromarray(img)                  # numpy → PIL（多余！）
    img = self.transform(img)                   # transform (PIL → tensor)
    img = img.numpy()                           # tensor → numpy（多余！）
    img = self.post_process(img)                # numpy 处理
    img = torch.from_numpy(img)                 # numpy → tensor（多余！）
    return img
```

**根因**：
- 每次 PIL ↔ numpy ↔ tensor 转换都有内存拷贝和格式转换开销
- 不必要的来回转换增加 ~5-15ms/样本
- 多个 worker 并行时开销叠加

**修复方案**：
```python
# 方案：统一数据格式，减少中间转换
def __getitem__(self, idx):
    img = Image.open(self.files[idx])
    img = self.transform(img)              # PIL → tensor（1次转换）
    # 后续处理直接用 tensor 操作
    img = self.tensor_post_process(img)    # 全程 tensor，无转换
    return img
```

---

## 附录：代码级排查清单

### P0：D2H/H2D 同步反模式

- [ ] 代码中是否有 Python `or`/`and`/`if` 对 0 维 tensor 操作？
- [ ] 是否有 `.cpu().op().cuda()` / `.cpu().op().npu()` 设备往返？
- [ ] 是否有循环内 `.item()` 逐元素取值？
- [ ] 是否有 `torch.tensor(scalar).to(device)` 每次创建新 tensor？
- [ ] `forward()` 中是否有 `if tensor.isnan()` 类判断？
- [ ] `torch.where` 的 condition 是否来自 `.item()` 的 Python bool？
- [ ] `optimizer.step()` 前是否有 `(grad==0).all()` 检查？
- [ ] 推理/生成循环内是否有每层每步的 `.cpu()` 取值 + `.to(device)` 搬回？（应预计算 + 延迟同步，见 1.8）

### P0：碎片化设备间拷贝

- [ ] 是否有嵌套循环逐个 `to_device`？
- [ ] `data.to(device)` 是否使用 `non_blocking=True`？
- [ ] 是否有 for 循环内逐次 `.cpu()` + `.to()` 的模式？

### P1：算子效率

- [ ] 是否有 `torch.inverse` 等 NPU 上低效的算子？
- [ ] 是否有 `reshape`+`permute`+`flatten` 隐式拷贝链？
- [ ] 是否有 `np.where` 全量扫描可以用 `defaultdict` 替代？
- [ ] 是否有多维高级索引 `x[idx_a, idx_b]` / 多维散射赋值？（应展平为 1D `index_select` / `index_copy_`，见 3.4）
- [ ] profiling 中是否出现 `aclnnIndex` 或 AI_CPU 回退？（算子映射速查见 3.5）
- [ ] 含 LoRA/PEFT 的推理是否未 merge 权重？（应融合后部署，见 3.6）

### P1：CPU 端算法

- [ ] 是否有 O(N×G) 全量扫描可以用 O(N) 替代？
- [ ] 是否有静态文件重复读取无缓存？
- [ ] 是否有 `shapely.contains(Point(x,y))` 逐点循环？
- [ ] 是否有函数内部重复 `import`？
- [ ] 是否有 Python `while` 循环可以用 numpy 向量化替代？
- [ ] 是否有 `try/except FileNotFoundError` 可以用 `is_file()` 预检替代？

### P2：非连续 Tensor

- [ ] 是否有 `permute` 后立即 `view` 触发隐式 `contiguous()`？
- [ ] 是否有冗余的频繁 `contiguous()` 调用？
- [ ] 循环内是否有不变条件下的 reshape / `.to()` / 常开 profiling？（应外提或条件化，见 5.3）

### P2：小 Tensor + Kernel Launch

- [ ] 是否有 `nn.Sequential` 对小 tensor 逐个调用子模块？
- [ ] `forward` 中是否有 `torch.npu.synchronize()` 埋点？
- [ ] 是否有 for 循环内逐次 D2H/H2D（reshape 场景）？

### P2：数据流水线

- [ ] 是否有多类型分支处理可以用 numpy 统一？
- [ ] DataLoader worker 是否有单样本处理 > 4s 的慢函数？（导致 round-robin 周期性阻塞）
- [ ] `filter_process` 中是否有 `[Point(x,y) for ...]` 逐个构造？（应改为 `shapely.points()` 批量构造）
- [ ] `shapely.contains()` 是否有逐点循环？（应配合 `prepared.prep()` 使用）
- [ ] 是否构建了 `STRtree` 但未使用，仍用双重循环线性扫描？（应使用 `tree.query()` 批量查询）
- [ ] 是否有 `poly.project(Point(p))` 列表推导？（应改为 `shapely.project()` 向量化）
- [ ] 是否有 `for shift_i: np.roll()` O(N²) 旋转枚举？（应改为 `stride_tricks` 零拷贝）
- [ ] 是否有 `boundary.interpolate(distance)` 列表推导？（应改为 `shapely.line_interpolate_point()` 向量化）
- [ ] 是否有 O(n²) `buffer().intersection().union()` IoU 矩阵？（应用 STRtree 预过滤）
- [ ] 是否有逐节点/逐链路 `contains()` / `distance()` 循环？（应批量构造 + 向量化）
- [ ] 是否有 `[g for g in geoms if g.intersects(poly)]` 线性扫描？（应用 STRtree 预过滤）
- [ ] 是否有 `copy.deepcopy(numpy_array)`？（应改为 `.copy()` 或 `np.array()`）
- [ ] 是否有 `[[x[i], y[i]] for i in range(len(x))]` 手动索引循环？（应用 `np.column_stack`）

### P0：DataLoader 配置与架构

- [ ] `num_workers` 是否为 0？（应设为 4-16，配合 CPU 核心数）
- [ ] 是否每个样本读取 5+ 个小文件？（应合并为 LMDB/HDF5/WebDataset 格式）

### P1：DataLoader 代码模式

- [ ] `__getitem__` 是否返回 PIL Image / Python dict / list？（应在 worker 内转为 tensor）
- [ ] DataLoader 是否未设置 `pin_memory=True`？（GPU/NPU 训练必须开启）
- [ ] 自定义 `collate_fn` 中是否有复杂运算？（应移到 `__getitem__` 中并行执行）
- [ ] `Dataset.__init__` 是否加载全量数据到内存？（应只加载索引，按需读取）
- [ ] 是否每 epoch 重复确定性预处理？（应预计算并缓存到磁盘）
- [ ] `__getitem__` 中是否有多次 PIL ↔ numpy ↔ tensor 转换？（应统一格式减少中间转换）

---

## 附录：影响评估总表

### 🔴 P0 关键（必须立即修复）— 16 个案例

| 案例 | 问题模式 | 预估收益 | 实测数据 |
|------|---------|---------|---------|
| 1.1 | `or`/`and`/`if` 对 0 维 tensor → 隐式 `.item()` | 8-15% | 4000 次 D2H/step = 1.2s |
| 1.2 | `.cpu().op().cuda()` 设备往返 | 5-10% | 70%+ 时间浪费在调度 |
| 1.4 | 循环内 `.item()` 逐元素取值 | 5-10% | N × 300μs |
| 1.8 | 循环内每层每步 D2H 取值再搬回（同步屏障叠加） | 20-25% | 同步 5238 → 738 次，150.1s → 7.8s |
| 2.1 | 嵌套循环逐个 `to_device` | 3-5% | 60+ 次 H2D/step |
| 3.1 | `torch.inverse` LU 分解低效 | 5-10% | 70%+ 调度开销 |
| 3.2 | `reshape`+`permute`+`flatten` 隐式拷贝 | 5-8% | reshape 热点 1.2s |
| 3.3 | `np.where` O(N×G) 全量扫描 | 5-8% | Straggler 7.3s vs 4.4s |
| 3.4 | 多维高级索引/散射 → AI_CPU 回退 | 35-40% | 81ms → 0.17ms/call，244s → 1.5s |
| 4.1 | `shapely` 逐点循环 vs 向量化 | 10-15% | 1.27s → 0.1-0.3s |
| 6.1 | `nn.Sequential` 小 tensor Kernel Launch | 5-8% | Sequential 热点 1.2s |
| 6.3 | for 循环内逐次 D2H + H2D | 5-8% | 80 次同步阻塞 |
| 7.5 | DataLoader worker 慢 + round-robin 阻塞 | 10-15% | 周期性 15-22s 冲高 |
| 7.6 | `filter_process` Point 批量构造缺失 | 8-10% | 1.76s → 0.2-0.4s |
| 7.20 | `num_workers=0` 单进程数据加载 | 10-20% | GPU 频繁等待 CPU |
| 7.24 | 大量小文件逐文件读取 IOPS 饱和 | 5-10% | 磁盘 IOPS 瓶颈 |

### 🟡 P1 重要（应尽快修复）— 30 个案例（含 2 个交叉引用）

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 1.3 | `torch.tensor().to(device)` 每次创建新 tensor | 1-3% |
| 1.5 | `forward` 中 `if x.isnan()` 判断 | 1-3% |
| 1.6 | `optimizer.step()` 前 `(grad==0).all()` 检查 | 1-2% |
| 1.7 | `torch.where` 条件来自 `.item()` 的 bool | 1-2% |
| 2.2 | DataLoader 未使用 `non_blocking=True` | 1-3% |
| 3.5 | 多维 gather/scatter 算子映射差异（GatherV3 vs GatherElementsV2） | 视访问模式，~200x |
| 3.6 | 推理阶段 LoRA 分支未融合（每步冗余算子链） | 5-8% |
| 4.2 | 重复文件读取无缓存 | 3-5% |
| 4.3 | `FileNotFoundError` 异常路径 | 1-3% |
| 4.5 | Python `while` 循环可向量化 | 2-5% |
| 5.1 | `permute()` 后立即 `view()` 隐式拷贝 | 2-5% |
| 6.2 | `forward` 中 `synchronize()` 埋点 | 3-5% |
| 7.2 | 静态文件重复读取无缓存（同 4.2） | 3-5% |
| 7.3 | `FileNotFoundError`（同 4.3） | 1-3% |
| 7.7 | STRtree 构建但未使用 | 3-5% |
| 7.8 | `poly.project(Point())` 列表推导（×3） | 2-4% |
| 7.9 | `np.roll()` O(N²) 旋转枚举（×3） | 2-4% |
| 7.10 | `interpolate(distance)` 列表推导 | 2-3% |
| 7.11 | O(n²) IoU 矩阵双重循环 | 3-5% |
| 7.12 | SD map 逐节点 contains/distance | 2-3% |
| 7.13 | 线性扫描替代 STRtree | 2-3% |
| 7.14 | `contains(Point(x,y))` 逐坐标循环 | 1-2% |
| 7.15 | `copy.deepcopy()` 在热路径 | 1-3% |
| 7.17 | `__getitem__` 返回 PIL/Python 对象 | 2-4% |
| 7.18 | 未使用 `pin_memory=True` | 1-3% |
| 7.19 | 自定义 `collate_fn` 中重操作 | 2-4% |
| 7.21 | `__init__` 加载全量数据 → COW 内存膨胀 | 3-5% |
| 7.22 | 每 epoch 重复确定性预处理 | 2-4% |
| 7.23 | `__getitem__` 中 GIL 阻塞 | 2-5% |
| 7.25 | PIL ↔ numpy ↔ tensor 多次转换 | 1-3% |

### 🟢 P2 一般（有时间再修）— 5 个案例

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 4.4 | 函数内部重复 `import` | < 1% |
| 5.2 | 频繁冗余 `contiguous()` 调用 | < 1% |
| 5.3 | 循环内冗余计算（循环不变量未外提） | < 1% |
| 7.4 | 多类型分支处理 `z` 坐标 | < 1% |
| 7.16 | 手动 `for i in range` 构建坐标 | < 1% |

---

> **文档版本**：v1.3
> **最后更新**：2026-11-02
> **案例总数**：49 个独立案例 + 2 个交叉引用（🔴 P0: 16 个, 🟡 P1: 28 个独立 + 2 个引用, 🟢 P2: 5 个）
