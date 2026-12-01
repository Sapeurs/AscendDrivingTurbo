# NPU 低效代码案例集

> 本文系统梳理华为昇腾 NPU 上常见的低效**代码写法**与性能陷阱，全部来自实际项目训练/推理优化过程中发现的真实案例。用于其他项目逐条排查代码中的 NPU 低效点。

---

## 目录

- [一、D2H / H2D 同步反模式（最高优先级）](#一d2h--h2d-同步反模式最高优先级)
- [二、碎片化设备间拷贝](#二碎片化设备间拷贝)
- [三、算子在 NPU 上的效率差异](#三算子在-npu-上的效率差异)
  - [3.1-3.8 算子效率与适配](#案例-31torchinverse-lu-分解路径低效)
  - [3.9 二元运算隐式广播 — NPU 物理复制小操作数](#案例-39二元运算隐式广播--npu-物理复制小操作数显式-expand-优化)
  - [3.10 nn.Conv2d/nn.BatchNorm2d 循环引起 TransData 转换消除](#案例-310nnconv2d--nnbatchnorm2d-循环引起的-transdata-转换消除)
  - [3.11 torch.amax dim 非末尾维度 — 反向 tie-count ReduceSum 跌入标量慢路径](#案例-311-torchamax-dim-非末尾维度--反向-tie-count-reducesum-跌入标量慢路径)
  - [3.12 torch.inverse 替换为 NPU 专用融合算子 ad_driving.cloud_solve_inv](#案例-312-torchinverse-替换为-npu-专用融合算子-ad_drivingcloud_solve_inv)
  - [3.13 [B,1, M, K]@[B,N, K, 1] 模式矩阵乘优化为 [B, M, K]@[B, K, N]](#案例-313b1-m-kbn-k-1模式矩阵乘优化为b-m-kb-k-n)
  - [3.14 nn.Conv2D 算子 kernel_size=1、stride=1 优化为 Matmul](#案例-314nnconv2d算子kernel_size1stride1优化为matmul)
- [四、CPU 端低效算法](#四cpu-端低效算法)
- [五、非连续 Tensor 与隐式数据拷贝](#五非连续-tensor-与隐式数据拷贝)
- [六、小 Tensor + 高 Kernel Launch 开销](#六小-tensor--高-kernel-launch-开销)
- [七、数据流水线代码问题](#七数据流水线代码问题)
  - [7.1-7.4 基础数据加载问题](#案例-71npwhere-全量扫描导致-dataloader-阻塞)
  - [7.5-7.6 周期性冲高与复杂数据](#案例-75dataloader-worker-慢处理--round-robin-顺序消费阻塞--周期性冲高)
  - [7.7-7.16 Shapely 几何操作反模式](#案例-77strtree-构建了但未使用--逐点逐多边形线性扫描)
  - [7.17-7.25 DataLoader 源码级反模式（网络调研补充）](#案例-717__getitem__-返回-pil-图像--python-对象--跨进程序列化开销)
  - [7.26-7.33 训练管线代码反模式（含预处理批量化）](#案例-726torchwhere--索引赋值-替换为-masked_fill_)
  - [7.34 锁页内存与持久化 worker 配置方法](#案例-734如何配置代码启用锁页内存pin_memory与持久化-workerpersistent_workers)
- [八、GPU→NPU 迁移的算子改写与专用算子替换](#八gpu-npu-迁移的算子改写与专用算子替换)
  - 8.1-8.9 九个改写方法（mask 预计算、同步消除、matmul→mul+sum、indexing→mask、Cast、batchmatmul、解三角矩阵、SyncBatchNorm 分布式统计量、npu_fusion_attention 排布直通）
- [九、优化器低效配置与融合优化](#九优化器低效配置与融合优化)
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

> **严重度：🔴 P0 关键** | **预估收益：9-17%**（消除 4600 次 D2H 同步/step = 1.4s）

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
- 在梯度钩子中，若对每个参数做 `loss.isnan() or loss.isinf()` 检查，2300 个参数 × 2 次 = 4600 次 D2H 同步/step
- 单次 D2H 同步约 300μs，4600 次 = **1.4s/step 纯同步开销**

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
combine = rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())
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
combine = rotation.matmul(torch.inverse(intrinsic))

# 方案2：使用 NPU 专用算子（如果可用）
combine = rotation.matmul(ad_driving.npu_inverse_matrix(intrinsic))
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

> **严重度：🔴 P0 关键** | **预估收益：23-29%**（某多视角视频生成模型 推理实测：同步 6024 → 849 次，172.6s → 9.0s）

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

**性能影响**（某多视角视频生成模型推理实测）：6024 次同步 = 172.6s 纯同步开销；优化后 849 次、9.0s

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

> **严重度：🔴 P0 关键** | **预估收益：3-5%**（70+ 次 H2D/step，事务开销 >> 数据）

**问题代码**：
```python
# 反模式：三重循环逐个搬运（搬运与 Python 循环穿插）
for meta in batch['img_metas']:
    task_fields = meta.metainfo['seq_targets']
    for key, value in task_fields.items():
        if isinstance(value, list):
            for item in value:
                grouped[key].append(to_device(item, device))
```

**根因**：
- 三重循环 → 70+ 次独立 H2D 传输/step
- 每次固定事务开销 ~15μs → 事务开销 > 数据本身
- 穿插 Python 循环 → 无法异步 DMA → Overlap 破坏

**修复方案**：
```python
# 1) 先摊平出所有待搬运 tensor
pending = [item
           for meta in batch['img_metas']
           for value in meta.metainfo['seq_targets'].values()
           if isinstance(value, list)
           for item in value]

# 2) 一次批量上卡（1 次大批量连续传输）
moved = to_device_batched(pending, device)

# 3) 按原分组写回
cursor = 0
for meta in batch['img_metas']:
    for key, value in meta.metainfo['seq_targets'].items():
        if isinstance(value, list):
            grouped[key].extend(moved[cursor:cursor + len(value)])
            cursor += len(value)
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

### 案例 2.3：DDP 梯度归约未启用 `gradient_as_bucket_view=True` — 归约后多余 D2D 拷贝

> **严重度：🟡 P1 重要** | **预估收益：2-5%**（消除通信 buffer → 各 param.grad 的显存间拷贝；模型越大、层数越多收益越可观，大模型上可省 GB 级流量）

**问题代码**：
```python
# 反模式：显式关闭 gradient_as_bucket_view（或老版本默认 False）
model = DDP(model, gradient_as_bucket_view=False)

# 反模式：zero_grad 用 set_to_none=True，下一轮 Reducer 重建桶，抵消 view 收益
opt.zero_grad(set_to_none=True)
```

**根因**：
- DDP 反向传播时，梯度先写入连续的 flat buffer（桶），桶满即异步 allreduce。归约完成后，默认模式下通信 buffer 里的结果要**逐个参数 D2D 拷贝**回各自独立的 `.grad` 显存，模型越大、层数越多，这次拷贝越可观（大模型上达 GB 级流量 + 若干小拷贝核），直接表现为反向末尾 Free Time 收窄。
- `gradient_as_bucket_view=True` 让 `param.grad` 直接成为通信 bucket 的 view（切片），桶原地 allreduce 完成后 `.grad` 已就绪，**省掉这一次拷贝**。
- `optimizer.zero_grad(set_to_none=True)` 会把 `.grad` 置 `None`，下一轮 Reducer 重建桶，频繁触发会抵消 view 收益。

**修复方案**：
```python
# 修复：开启 gradient_as_bucket_view（新版 PyTorch 默认 True，确认别被显式关成 False）
model = DDP(model, gradient_as_bucket_view=True)

# 配合 set_to_none=False 保留 bucket view 不被释放
opt.zero_grad(set_to_none=False)

# 验证是否真的省了拷贝：多个 grad 的 untyped_storage 落在同一段 bucket 存储 = 命中 view
for p in model.parameters():
    if p.grad is not None:
        print(p.grad.untyped_storage().data_ptr())
        # 多个 grad 的 untyped_storage 相同 = 无独立拷贝

# 梯度裁剪场景：view 上原地操作最划算，无需额外 D2D 拷贝
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 和梯度累积配合：view 模式多次 .grad 累加都在桶上原地进行
if (step + 1) % accum == 0:
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); opt.zero_grad(set_to_none=False)
else:
    model.require_backward_grad_sync = False  # 中间步先不通信，只本地累加
```

**DDP 其他 Free Time 优化参数**：

| 参数 | 作用 | 默认 | 调优建议 |
|---|---|---|---|
| `static_graph` | 声明反向图每步不变，省掉每步冗余检查与桶重排 | False | 结构固定时设 True |
| `find_unused_parameters` | 每步扫描未参与反向的参数 | False | 能不设 True 就别设，开启增加 Host 开销 |
| `broadcast_buffers` | 每次前向广播 BN running stats 等 buffer | True | 用 SyncBN 替代或确认无跨卡共享时设 False |
| `bucket_cap_mb` | 通信桶大小（MB） | 25 | 小模型调小、大模型适度调大 |

```python
# 固定结构：开 static_graph、关 find_unused_parameters
model = DDP(model, static_graph=True, find_unused_parameters=False)

# BN buffer 同步治理：用 SyncBatchNorm 替代，关掉通用 buffer 广播
model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
model = DDP(model, broadcast_buffers=False)

# 桶大小调参：梯度总量小 -> 桶调小，重叠更充分
model = DDP(model, bucket_cap_mb=10)

# 负载不均 -> join 消除尾端空闲
for inputs, labels in loader:
    with model.join():
        loss = model(inputs).loss
        loss.backward()

# 通信压缩 hook（FP16 压缩，带宽受限时）
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
model.register_comm_hook(state=None, hook=default_hooks.fp16_compress_hook)

# 梯度累积下控制同步时机
model.require_backward_grad_sync = (step % accum == accum - 1)
```

**注意**：
1. `param.grad` 是桶的视图后，**跨 iter 原地写 grad 的自定义逻辑**（如自定义 grad hook、手动 `grad.data.copy_(...)`）可能踩脏 bucket，务必回归测试。
2. view 模式下推荐 `set_to_none=False`，避免每轮重建桶抵消收益。
3. 和手动梯度操作（`register_hook` 改 shape、分桶外的额外累加 buffer）组合时，需做精度对齐。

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
- 优先使用 NPU 专用算子（如 `ad_driving.npu_inverse_matrix`）
- 避免 `.cpu().cuda()` 往返
- 对于特定场景，考虑自定义算子

---

### 案例 3.2：`reshape` + `permute` + `flatten` 隐式数据拷贝

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（reshape 热点 1.4s）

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
- 1.4s 的 reshape 热点中，大量时间花在隐式拷贝上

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

> **严重度：🔴 P0 关键** | **预估收益：40-46%**（某多视角视频生成模型 推理实测：单点 94ms → 0.2ms，累计 281s → 1.7s）

**问题代码**：
```python
# 反模式：多维高级索引 → NPU 无原生算子 → 回退 AI_CPU（~94ms/call）
x_src = x[rows_b.unsqueeze(1), pos]
q_s = q[rows_b, slots_v]

# 反模式：多维散射赋值（IndexPutV2，~5.1ms/call）
out[rows_b, slots_v] = values
```

**根因**：
- Ascend NPU 的 AI_VECTOR_CORE 为规则访问模式设计（地址 = 基址 + 固定步长），没有通用地址计算单元
- 多维高级索引的访问地址任意随机，无法在硬件层预计算 → torch_npu 回退 AI_CPU 执行（数据 NPU↔CPU 搬移 + CPU 通用指令）
- 回退不仅单次耗时，还持续占用 NPU↔CPU 总线带宽

**性能影响**（某多视角视频生成模型推理实测，张量 [45, 2, 512, 3072]）：
- 多维高级索引：~94ms/call → 0.2ms/call，累计 281s → 1.7s
- 多维散射：22.7s → 5.6s
- 该项占整条推理管道耗时的 47.5%，是最大单项瓶颈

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
- 直接用 `torch.gather` 替代高级索引：需要 materialize 同形状索引张量（本例 1.41 亿元素），内存搬运开销更大（实测 337s，比回退还慢）——不是所有"框架 API 替换"都有益
- 多维 gather 映射 GatherElementsV2，比 1D GatherV3 慢约 190x（见案例 3.5）

---

### 案例 3.5：多维 gather/scatter 的硬件算子映射差异（GatherV3 vs GatherElementsV2）

> **严重度：🟡 P1 重要** | **预估收益：视访问模式而定**（1D gather 比多维 gather 快 ~190x）

**原理**：
- NPU AI_VECTOR_CORE 对 **1D 线性地址空间内的随机访问**有专用硬件单元 GatherV3：地址翻译简化为乘加（`flat_idx = row * stride + col`），支持批量请求合并，实际性能接近连续访问
- **多维 gather/scatter** 需要多维到一维的通用地址映射、跨行访问难以合并请求，无专用单元，退回 GatherElementsV2 / IndexPutV2

**Ascend 910B NPU 算子映射速查表**：

| 访问模式 | 映射算子 | 执行位置 | 实测性能 |
|----------|----------|----------|------|
| 多维高级索引 `x[idx]` | aclnnIndex | **AI_CPU 回退** | ~94ms/call |
| 多维 gather | GatherElementsV2 | AI_VECTOR | ~38ms/call |
| **1D index_select** | **GatherV3** | AI_VECTOR | **~0.2ms/call** |
| 多维散射 `out[idx] = v` | IndexPutV2 | AI_VECTOR | ~5.1ms/call |
| **1D index_copy_** | **ScatterUpdate** | AI_VECTOR | **~1.6ms/call** |

**修复方案**：按案例 3.4 展平为 1D primitive。

**排查方法**：用 Ascend Profiler 收集 trace，检查目标操作映射到的算子名——出现 `aclnnIndex`（AI_CPU 回退）或 GatherElementsV2/IndexPutV2 时，改写为 1D 版本。

**通用化到其它硬件**：
- GPU：Tensor Core 对特定矩阵形状有极致优化，内存访问要求 coalesced
- TPU：XLA 编译器对循环不变量和重复模式有激进融合优化
- CPU：SIMD 向量化充分优化，但随机内存访问同样被惩罚

---

### 案例 3.6：推理阶段 LoRA 分支未融合（每步冗余算子链）

> **严重度：🟡 P1 重要** | **预估收益：5-8%**（某多视角视频生成模型 推理实测：Computing 时间减少 48.4s）

**问题代码**：
```python
# 反模式：推理时仍走 LoRA 分支
y_base = F.linear(x, self.weight, self.bias)
lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
y = y_base + lora_out
```

**根因**：
- LoRA 的更新量 `ΔW = scaling × B @ A` 与输入 x 无关，是常量矩阵，可预先融合：`W_fused = W + scaling × B @ A`
- 未融合时每层 forward 额外执行 2 次 MatMul + 1 次 Mul + 1 次 Add + 1 次 Cast；428 层 × 50 步去噪 = 21,400 次前向传播，累积 48.4s

**修复方案**：
```python
with torch.no_grad():
    module.weight.copy_(module.weight + module.scaling * (module.lora_B @ module.lora_A))
del module.lora_A, module.lora_B   # 释放 LoRA 参数显存
# LoRA/PEFT 生态可直接用 module.merge()
```

**注意事项**：融合不可逆（覆盖 W 与 A/B）——保留原始模型用于微调，仅在推理部署时融合。

### 案例 3.7：Linear 层性能优化（in_channels 16 对齐）

> **严重度：🟡 P1 重要** | **预估收益：65倍**（实测单层 Linear 耗时从 13ms 降至 0.2ms）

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
- 65 倍加速：单层 Linear 耗时从 13ms 降至 0.2ms
- 零精度损失：数学等价，输出结果完全一致
- Checkpoint 兼容：保存/加载钩子确保与原始模型权重互通，无需重新训练
- RNG 一致性：参数初始化消耗相同的随机数序列，下游层初始化不受影响
- 最小侵入：仅需替换 nn.Linear 为 PadLinear，并在 forward 中添加 F.pad

**适用条件**
- NPU 硬件要求矩阵维度 16 对齐
- in_channels 不是 16 的整数倍时收益显著
- 当 in_channels 已经是 16 的倍数时，padded_in_channels == in_channels，不引入额外开销

### 案例 3.8：用 bev_pool_v3 替换 bev_pool_v2（BEV 池化算子升级）
> **严重度：🟡 P1 重要** | **预估收益：随特征数（n_ranks）规模增长；输出空间过大（B*D*H*W*C 约 1e8 量级）时提升不明显**

**问题代码**：
```python
import torch, torch_npu
from ad_driving import bev_pool_v2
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
from ad_driving import bev_pool_v3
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

### 案例 3.10：`nn.Conv2d` / `nn.BatchNorm2d` 循环引起的 TransData 转换消除

> **严重度：🟡 P1 重要** | **预估收益：3-8%**（消除循环内 N×4 次 TransData，降至 0 次；最终输出 1 次 5HD→NCHW）

**问题代码**：
```python
# 反模式：conv2d + batchnorm 循环结构，每轮都触发 NCHW↔5HD 格式转换
# 标准 nn.Conv2d / nn.BatchNorm2d 要求 NCHW 格式输入
# NPU 底层 Conv2d / BN 算子高效路径需要 5HD（NCHWD）格式
# → GE 在每轮循环中自动插入 TransData: NCHW→5HD（输入）+ 5HD→NCHW（输出）
# N 轮 conv+bn 循环 = N × 4 次 TransData（每轮 conv 输入/输出各 1 次 + bn 输入/输出各 1 次）

conv_list = [nn.Conv2d(C_in, C_out, 3, padding=1).npu() for _ in range(N)]
bn_list = [nn.BatchNorm2d(C_out).npu() for _ in range(N)]

features = []
for i in range(N):
    out = conv_list[i](x)          # TransData: NCHW→5HD → Conv2d → TransData: 5HD→NCHW
    out = bn_list[i](out)          # TransData: NCHW→5HD → BN → TransData: 5HD→NCHW
    features.append(out)
```

**根因**：
- **TransData 是 NPU 特有的格式转换算子**：标准 `nn.Conv2d` / `nn.BatchNorm2d` 的输入/输出为 NCHW（4D）格式，而 NPU 底层 Conv2d / BN 算子高效路径需要 5HD（NCHWD，5D）格式。GE 在每次算子调用时自动插入 TransData 节点做隐式格式转换
- **循环内逐次调用放大 TransData 次数**：N 轮 conv+bn 循环产生 N×4 次 TransData
- **TransData 本身无有效计算**：纯粹的数据搬运算子，占用 AI Core 时间但不对数据做任何数值变换

**关键发现**：`ad_driving` 模块提供的 `cloud_conv2d` 和 `cloud_batch_norm` 算子**原生支持 5HD 格式输入输出**。将 `nn.Conv2d` / `nn.BatchNorm2d` 继承重写为 `myconv2d` / `mybatchnorm`，替换后在整个数据流内全部使用 5HD 格式流转，最终输出时统一转回 NCHW。TransData 从 N×4 降至 **0 次**（循环内）+ **1 次**（最终输出转换）。

**修复方案**：

**Step 1：继承 `nn.Conv2d` / `nn.BatchNorm2d` 封装 `myconv2d` / `mybatchnorm`**

```python
# my_ops.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.modules.utils import _pair
from torch.overrides import has_torch_function_variadic, handle_torch_function
from typing import Optional, Sequence
import ad_driving
import torch_npu


# ─── myconv2d：继承 nn.Conv2d，仅重写 _conv_forward ───

class myconv2d(nn.Conv2d):
    """继承 nn.Conv2d，替换 _conv_forward 为 cloud_conv2d 调用。
    接口与 nn.Conv2d 完全兼容（__init__ 不变），支持 5HD 格式直通。"""

    def _conv_forward(self, input: Tensor, weight: Tensor, bias: Optional[Tensor]):
        if self.padding_mode != "zeros":
            return F.conv2d(
                F.pad(
                    input, self._reversed_padding_repeated_twice, mode=self.padding_mode
                ),
                weight,
                bias,
                self.stride,
                _pair(0),
                self.dilation,
                self.groups,
            )
        return ad_driving.cloud_conv2d(
            input, weight, bias, self.stride, self.padding,
            (self.dilation[0],), False, self.groups
        )

    def forward(self, input: Tensor) -> Tensor:
        return self._conv_forward(input, self.weight, self.bias)


# ─── nn_function_mybatch_norm：cloud_batch_norm 的函数式封装 ───

def nn_function_mybatch_norm(
    input: Tensor,
    running_mean: Optional[Tensor],
    running_var: Optional[Tensor],
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    training: bool = False,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> Tensor:
    if has_torch_function_variadic(input, running_mean, running_var, weight, bias):
        return handle_torch_function(
            F.batch_norm,
            (input, running_mean, running_var, weight, bias),
            input,
            running_mean,
            running_var,
            weight=weight,
            bias=bias,
            training=training,
            momentum=momentum,
            eps=eps,
        )
    if training:
        _verify_batch_size(input.size())
    result = ad_driving.cloud_batch_norm(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps
    )
    return result[0]


def _verify_batch_size(size):
    size_prods = size[0]
    for i in range(len(size) - 2):
        size_prods *= size[i + 1]
    if size_prods == 1:
        raise ValueError("Expected more than 1 value per channel when training")


# ─── mybatchnorm：继承 nn.BatchNorm2d，仅重写 forward ───

class mybatchnorm(nn.BatchNorm2d):
    """继承 nn.BatchNorm2d，替换 forward 为 cloud_batch_norm 调用。
    接口与 nn.BatchNorm2d 完全兼容（__init__ 不变），支持 4D/5D 输入。"""

    def _check_input_dim(self, input):
        if input.dim() != 4 and input.dim() != 5:
            raise ValueError(f"expected 4D or 5D input (got {input.dim()}D input)")

    def forward(self, input: Tensor) -> Tensor:
        # self._check_input_dim(input)  # 放宽维度检查，允许 5HD（5D）输入
        if self.momentum is None:
            exponential_average_factor = 0.0
        else:
            exponential_average_factor = self.momentum

        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.add_(1)
            if self.momentum is None:
                exponential_average_factor = 1.0 / float(self.num_batches_tracked)
            else:
                exponential_average_factor = self.momentum

        if self.training:
            bn_training = True
        else:
            bn_training = (self.running_mean is None) and (self.running_var is None)

        return nn_function_mybatch_norm(
            input,
            self.running_mean if not self.training or self.track_running_stats else None,
            self.running_var if not self.training or self.track_running_stats else None,
            self.weight,
            self.bias,
            bn_training,
            exponential_average_factor,
            self.eps,
        )
```

**Step 2：在 SegmentNet 数据流中替换，5HD 全程流转，最终输出转回 NCHW**

```python
# SegmentNet forward — 替换后，整个数据流内全部使用 5HD 格式流转

def trans_5hd_to_nchw(input, padding_start):
    """将 5HD 格式 tensor 转回 NCHW 格式"""
    c = input.shape[1] * input.shape[4]
    result = input.permute(0, 1, 4, 2, 3).contiguous().reshape(
        input.shape[0], c, input.shape[2], input.shape[3]
    )
    if c > padding_start:
        result = result[:, :padding_start, :, :]
    result = torch_npu.npu_format_cast(result, 2)  # 2 = NCHW format
    return result


class SegmentNet(nn.Module):
    # ... __init__ 中将 nn.Conv2d → myconv2d, nn.BatchNorm2d → mybatchnorm ...

    def forward(self, x):
        if isinstance(x, Sequence) and len(x) == 1:
            x = x[0]

        # 所有 stages 内部使用 myconv2d / mybatchnorm
        # cloud_conv2d / cloud_batch_norm 原生支持 5HD，数据全程保持 5HD 格式
        # 循环内 0 次 TransData
        for idx in range(len(self.stages)):
            x = self.stages[idx](x)

        # 最终输出：5HD → NCHW（仅 1 次转换）
        if device_type == "NPU" and x.dim() == 5:
            x = trans_5hd_to_nchw(x, self.norm.weight.shape[0])

        return x
```

**修复前后对比**：

```
修复前（nn.Conv2d + nn.BatchNorm2d 循环）:
  NCHW → [TransData→5HD → Conv2d → TransData→NCHW] → [TransData→5HD → BN → TransData→NCHW] × N轮
  TransData 次数 = N × 4（循环内每轮 4 次）

修复后（myconv2d + mybatchnorm，5HD 全程流转）:
  NCHW → [cloud_conv2d(5HD) → cloud_batch_norm(5HD)] × N轮 → trans_5hd_to_nchw(1次)
  TransData 次数 = 0（循环内）+ 1（最终输出转换）
```

| 方案 | 循环内 TransData | 最终输出转换 | 总 TransData | 实现难度 |
|------|-----------------|-------------|-------------|---------|
| 原始（nn.Conv2d + nn.BatchNorm2d 循环） | N × 4 | 0 | N × 4 | — |
| 修复（myconv2d + mybatchnorm，5HD 流转） | **0** | **1** | **1** | 中（继承重写 + 转换函数） |

**封装设计要点**：

| 设计点 | 说明 |
|--------|------|
| 继承而非重写 | `myconv2d(nn.Conv2d)` / `mybatchnorm(nn.BatchNorm2d)` 继承父类，`__init__` 完全不变，仅重写 `_conv_forward` / `forward` |
| 接口兼容 | 参数、属性、`state_dict` 与 `nn.Conv2d` / `nn.BatchNorm2d` 完全一致，可直接 `load_state_dict` |
| 5D 输入支持 | `mybatchnorm._check_input_dim` 放宽为 4D 或 5D，允许 5HD（5D）输入直通 |
| cloud_batch_norm 返回值 | 返回 tuple，`result[0]` 为输出 tensor |
| padding_mode 处理 | `myconv2d._conv_forward` 中 `padding_mode != "zeros"` 时回退到标准 `F.conv2d` |
| torch_function 兼容 | `nn_function_mybatch_norm` 处理 `has_torch_function_variadic` 分发 |
| 转换函数 | `trans_5hd_to_nchw`：permute(0,1,4,2,3) → reshape → slice(去 padding) → format_cast(NCHW) |

**替换操作**：
```bash
# Step 1: 检查代码中循环内 Conv2d/BatchNorm 调用
grep -rn "for.*in.*:" <code_path> --include="*.py" -A10 | grep -B5 "nn\.Conv2d\|nn\.BatchNorm2d"

# Step 2: 全局替换（仅在循环结构 / SegmentNet 数据流中）
# nn.Conv2d → myconv2d
grep -rn "nn\.Conv2d" <code_path> --include="*.py"
# nn.BatchNorm2d → mybatchnorm
grep -rn "nn\.BatchNorm2d" <code_path> --include="*.py"

# Step 3: 在最终输出处添加 5HD→NCHW 转换
grep -rn "def forward" <code_path> --include="*.py" -A20 | grep -B5 "stages\|self\.norm"
```

**验证方法**：
```bash
# 检查 ad_driving 是否可用
python -c "import ad_driving; print('cloud_conv2d:', hasattr(ad_driving, 'cloud_conv2d')); print('cloud_batch_norm:', hasattr(ad_driving, 'cloud_batch_norm'))"

# 用 Profiling 确认 TransData 大幅减少
# 修复前：N×4 个 TransData 算子节点
# 修复后：0 个循环内 TransData，仅 1 次 trans_5hd_to_nchw

# 确认权重加载兼容
python -c "
from my_ops import myconv2d, mybatchnorm
import torch
conv = myconv2d(64, 128, 3, padding=1)
bn = mybatchnorm(128)
print('conv.weight shape:', conv.weight.shape)  # 应与 nn.Conv2d 一致
print('bn.weight shape:', bn.weight.shape)      # 应与 nn.BatchNorm2d 一致
print('state_dict keys:', list(conv.state_dict().keys()))  # 应与 nn.Conv2d 一致
"
```

**注意事项**：
- `myconv2d` / `mybatchnorm` 继承自 `nn.Conv2d` / `nn.BatchNorm2d`，`__init__` 参数完全不变，替换时只需改类名
- `mybatchnorm._check_input_dim` 放宽为允许 4D 和 5D 输入（注释掉或修改原 4D 限制）
- `cloud_batch_norm` 返回 tuple，取 `result[0]` 作为输出
- `trans_5hd_to_nchw` 的 `padding_start` 参数为实际通道数（`self.norm.weight.shape[0]`），用于去除 5HD 格式的 C 维 padding
- `torch_npu.npu_format_cast(result, 2)` 中 `2` 表示 NCHW format
- 权重加载：`state_dict` 的 key 与 `nn.Conv2d` / `nn.BatchNorm2d` 完全一致，可直接 `load_state_dict`
- `ad_driving` 模块需在 NPU 环境中可用（`import ad_driving`）
- 非循环/非 SegmentNet 数据流中的 `nn.Conv2d` / `nn.BatchNorm2d` 无需替换（单次调用的 TransData 开销可忽略）

---

### 案例 3.9：二元运算隐式广播 — NPU 物理复制小操作数（显式 expand 优化）

> **严重度：🟡 P1 重要** | **预估收益：单次约 10ms，多处累积 3-5%**

**问题代码**：
```python
# mask shape 为 [83264, 48, 1]，features 为 [83264, 48, 9]
features = features * mask
```

**根因**：
- GPU 会把广播"融合"进乘法 kernel（每个线程按需取数），不产生额外数据搬运
- `torch_npu` 拿到 shape 不一致的两个输入时，可能先把 mask **物理复制**成 `[83264, 48, 9]`（约 144 MB），再执行同形乘法——白白多写又多读一遍
- 这是 NPU 上的通用问题：凡是二元运算带隐式广播、且小操作数被复制放大时，都可能触发物理拷贝

**性能影响**：
- 额外 144 MB 物理拷贝 + 额外一次完整 HBM 读写
- 数据流量从 ~304 MB 膨胀到 ~576 MB，接近翻倍
- 单次约 10ms，在 forward 中多处出现时累积显著

**修复方案**：
```python
# 显式 expand 成视图后再运算，消除物理拷贝
features = features * mask.expand_as(features)
```

**要点**：
- `expand` 只修改步长（stride）元数据，不搬任何数据（零拷贝视图），两个输入 shape 一致后走同形快路径
- 数据流量从 ~576 MB 降到 ~304 MB，接近减半
- 数值完全等价
- **通用手法**：NPU 上凡是二元运算带隐式广播、且小操作数被复制放大的，都值得显式 `expand`

---

### 案例 3.11：`torch.amax` dim 非末尾维度 — 反向 tie-count ReduceSum 跌入标量慢路径

> **严重度：🟡 P1 重要** | **预估收益：端到端 ~14ms（单次反向 11.2ms → 3.5ms；其中 ReduceSum 单项 9.7ms → 0.72ms，13.5 倍）**

**问题代码**：
```python
# 反模式：amax 的归约维在 shape 中间
bev_feats_mid = bev_feats_mid.amax(dim=[2, -3])
# 输入: [B, C, 2, 4, H, W] — 6 维张量，dim=2 和 dim=3 在中间
# 输出: [B, C, H, W]
```

**根因**：
- NPU 归约操作的 kernel 派发路径取决于归约维是否在末尾。"中间维 + INT64 累加"两个慢条件**同时命中**时跌入标量慢路径（profiling 显示 95.8% 标量指令，向量计算仅占 2%）
- 正向 amax 归约 FLOAT 特征，有向量快路径（267µs）；反向 tie-count（统计并列最大值个数以均分梯度）对 bool mask 求和，PyTorch 固定输出 **INT64**，无向量路径
- 归约维在中间导致每组待求和元素在内存中离散分布（最远相距 14 万元素，约 1.1MB 地址跨度），标量逐元素跳着取数 → ReduceSum 单项 9713µs，占反向整链 87%
- **flatten 合并相邻维度无效**：`flatten(2, 3).amax(dim=2)` 后归约维仍在 shape 中间（`[B, C, 8, H, W]` 中 dim=2 非末尾），kernel 派发路径不变

**性能影响**（shape `[2, 192, 2, 4, 100, 200]`，反向出现 2 次）：

| 方向 | 优化前 | 优化后 | 变化 |
|------|--------|--------|------|
| 正向 amax | 267µs | 875µs（物化 568 + 归约 307） | +608µs（变慢） |
| 反向 amax_backward | 11210µs | 3532µs | −7678µs（变快） |
| **合计** | **11477µs** | **4407µs** | **−7070µs ≈ 7.1ms** |

单次正向+反向链路合计省 ~7.07ms，反向出现 2 次，端到端合计降低 ~14ms（≈14.1ms）。

**修复方案**：
```python
# permute 将归约维挪到末尾，配合 amax(dim=[-2, -1])
bev_feats_mid = bev_feats_mid.permute(0, 1, 4, 5, 2, 3).amax(dim=[-2, -1])
# [B, C, 2, 4, H, W] → permute → [B, C, H, W, 2, 4] → amax(dim=[-2,-1]) → [B, C, H, W]
```

permute 本身零拷贝（只改 stride 元数据），adapter 检测到非连续输入后插入显式 Transpose 物化（~0.6ms，跑满 HBM 带宽），将数据按新布局落盘。归约维物理连续后，ReduceSum 换到末尾维 FLOAT 累加路径（720µs，13.5 倍提升）。两个慢条件（中间维 + INT64）被 permute 一次性同时打破。

**注意事项**：
- 正向小幅变慢、反向大幅变快，净收益来自反向；若代码只有正向无反向（如纯推理），需评估物化开销是否值得
- **flatten 无效**：只合并维度标签，归约维仍在中间，kernel 路径不变；必须用 permute 重排维度顺序
- 适用条件：归约维在中间的 `amax`/`amin`/`sum`/`mean` 等操作，且 permute 后不破坏下游算子输入要求
- 以实测为准：换 kernel 派发路径的收益无法纯靠理论预判，落地前用 profiler 对比确认

---

### 案例 3.12：`torch.inverse` 替换为 NPU 专用融合算子 `ad_driving.cloud_solve_inv`

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（消除 LU 分解多算子调度，单次融合 kernel 完成矩阵求逆）

**问题代码**：
```python
# 反模式：torch.inverse 在 NPU 上走通用 LU 分解路径，拆解为多个小算子频繁 Launch
result = torch.inverse(matrix)
```

**根因**：
- `torch.inverse` 在 NPU 上未走专用路径，拆解为 LU 分解 + 三角求解等大量小算子，频繁 Launch
- AI Core 利用率极低，70%+ 时间浪费在调度开销（同案例 3.1）

**修复方案**：
```python
# 使用 NPU 专用融合算子 ad_driving.cloud_solve_inv
# （单次融合 kernel 完成矩阵求逆，替代 LU 分解多算子调度）
import ad_driving

result = ad_driving.cloud_solve_inv(matrix)
```

**算子特性**：
- 输入 `(*, N, N)`，支持 float32/float16，输出同形状同 dtype，满足 `x @ y = I`
- 正向：单次融合 kernel `npu_cloud_solve_inv`，消除 LU 分解的多算子调度
- 反向：自定义梯度公式 `grad_x = -(y^T @ grad_out @ y^T)`（`y = inv(x)`），无需重新求逆
- 相比早期 `ad_driving.npu_inverse_matrix`，修复了 shape 兼容性问题，支持任意 batch 维度

**注意事项**：
- 需安装 `ad_driving` 包（AscendDrivingTurbo 项目）并配置自定义算子路径（`ASCEND_CUSTOM_OPP_PATH`）
- 与案例 3.1 的关系：3.1 描述了问题并建议使用专用算子，本案例提供具体算子实现
- 与案例 1.2 的关系：若同时存在 `.cpu().cuda()` 设备往返，应先消除往返（案例 1.2），再替换为专用算子

### 案例 3.13：[B,1, M, K]@[B,N, K, 1]模式矩阵乘优化为[B, M, K]@[B, K, N]

> **严重度：🔴 P0 关键** | **预估收益：5-10%**（将大量小矩阵乘法合并为批量矩阵乘法，避免显式的 repeat 操作）

**问题代码**：
```python
coords = coords.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
img2lidars = img2lidars.view(B, N, 1, 1, 1, 4, 4).repeat(1, 1, W, H, D, 1, 1)
coords3d = torch.matmul(img2lidars, coords).squeeze(-1)[..., :3]
```

**根因**：
- 大量重复操作：将 coords (W×H×D×4) 和 img2lidars (B×N×4×4) 分别扩展为 (B×N×W×H×D×4×1) 和 (B×N×W×H×D×4×4)
- 内存占用巨大：以典型配置 B=1, N=6, W=200, H=100, D=64 为例，扩展后的张量大小约为：
coords: 1×6×200×100×64×4×1 × 4 bytes ≈ 0.12 GB
img2lidars: 1×6×200×100×64×4×4 × 4 bytes ≈ 0.49 GB
- NPU 效率低下：NPU 对大规模矩阵乘法有硬件加速，但对大量小矩阵的逐元素乘法效率较低，重复扩展操作导致内存带宽成为瓶颈

**修复方案**：
```python
coords = coords.view(1, 1, W*H*D, 4).repeat(B, N, 1, 1).permute(0, 1, 3, 2).contiguous()  # [B, N, 4, W*H*D] 
ret = torch.matmul(img2lidars, coords)
coords3d = ret.permute(0, 1, 3, 2).contiguous().view(B, N, W, H, D, 4)[..., :3]
```

**技术细节**
- 矩阵乘法合并：
原始：对每个 (b, n, w, h, d) 位置执行 [4×4] × [4×1] 的矩阵乘法
优化：将所有空间位置展平为 M = W×H×D，执行 (B,N,4,4) × (B,N,4,M) 的批量矩阵乘法
- 内存优化：
原始需要分配 ~0.6GB 临时内存（coords 扩展张量 ~0.12GB + img2lidars 扩展张量 ~0.49GB）
优化后仅需分配 ~0.12GB 量级的临时缓冲（减少约 80%）
- NPU 友好设计：
使用 contiguous() 确保内存连续性
批量矩阵乘法更好地利用 NPU 的矩阵计算单元（Cube Unit）

**经验总结**
- NPU 编程最佳实践：
优先使用批量矩阵乘法而非逐元素小矩阵运算
避免大规模 repeat/expand 操作，改用 broadcast 或 reshape
确保张量内存连续 (contiguous())
- 通用优化原则：
将计算密集型操作合并，减少 kernel launch 次数
优化内存访问模式，提高缓存命中率
在算法等价的前提下，选择硬件友好的实现方式

### 案例 3.14：nn.Conv2D算子kernel_size=1、stride=1优化为Matmul

> **严重度：🟡 P1 重要** | **预估收益：1-5%**（减少卷积调度开销）

**问题代码**：
```python
class Conv1x1Block(nn.Module):
    def __init__(self, c_in, c_out, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0, bias=bias)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.conv(x))
```

**修复方案**：
```python
class MatMulBlock(nn.Module):
    def __init__(self, c_in, c_out, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c_out, c_in))
        self.bias = nn.Parameter(torch.empty(c_out)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
    def forward(self, x):
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        # NHWC -> (N*H*W, C)
        x = x.permute(0, 2, 3, 1).reshape(-1, C)
        y = x @ self.weight.t()
        if self.bias is not None:
            y = y + self.bias
        y = F.relu(y)
        y = y.view(N, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return y
```

**经验总结**
- padding=0 才可直接 MatMul
若 padding>0，需要先显式 F.pad，再 MatMul；否则边缘零填充语义不同。dilation 对 1x1 核本身无影响，但 stride>1 不满足逐像素等价。

- groups=1 才是一个普通 MatMul
若 groups>1，应做分组 MatMul / bmm，每组独立线性变换。

- bias 和激活可融合
bias 可在 MatMul 后加；若后面接 ReLU/GELU 等，可考虑融合以减少额外 kernel 调度。
---

## 四、CPU 端低效算法

> 数据加载和预处理在 CPU 端执行，其效率直接影响 DataLoader 能否及时为 NPU 供数据。

### 案例 4.1：`shapely` 逐点循环 vs 向量化

> **严重度：🔴 P0 关键** | **预估收益：11-17%**（1.46s/样本 → 0.12-0.35s，快 4-12x）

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
- 实测慢 4~12 倍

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
def clip_valid_polyline(...):
    import shapely  # 每次调用都执行 import 逻辑
    ...
```

**修复方案**：
```python
# 文件顶部导入一次
import shapely

def clip_valid_polyline(...):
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

### 案例 4.6：`np.vectorize` 逐元素调用 Python 函数 — 伪向量化（改 Fancy Indexing 查表）

> **严重度：🔴 P0 关键** | **预估收益：视标签图尺寸（100 万元素标签图约 1-2s/样本 → ~10ms，快 110x+；理论分析值，未实测）**

**问题代码**：
```python
#  反模式：np.vectorize 包装"逐元素查表 + 范围判断"，每个元素一次完整 Python 调用
def remap_label(self, labels, use_primary):
    def _remap(elem):
        map_arr = self.map_arr_1 if use_primary else self.map_arr_2  #  循环不变量，却每元素判断一次
        if 0 <= elem < 256:
            return map_arr[elem]
        else:
            return self.ignore_label

    remap = np.vectorize(_remap)  #  这一行性能开销巨大
    return remap(labels)
```

**根因**：
- `np.vectorize` 名字有极强的误导性：它**不做任何向量化**，只是 for 循环的便捷封装，对输入数组的每个元素调用一次 Python 函数。NumPy 官方文档明确写明 "provided primarily for convenience, not for performance"
- 单元素综合开销量级 ~1-2μs，H×W 的标签图 = H×W 次调用：1024×1024 ≈ 100 万元素 → **单样本 1-2s 纯 Python 级开销**，发生在 DataLoader worker 中直接拖慢供数

**修复方案**：
```python
def remap_label(self, labels, use_primary):
    map_arr = self.map_arr_1 if use_primary else self.map_arr_2
    #  准备输出数组，默认填充 ignore_label（越界位置的值由预填充承担）
    new_labels = np.full_like(labels, self.ignore_label)
    #  创建掩码：只处理查表有效的标签范围 [0, 256)
    valid_mask = (labels >= 0) & (labels < 256)
    #  Fancy Indexing 一次性查表：map_arr[labels[valid_mask]] 一趟取出所有命中值
    if valid_mask.any():
        new_labels[valid_mask] = map_arr[labels[valid_mask]]
    return new_labels
```

改写三要点：
1. **越界语义改为"预填充 + 掩码"**：`np.full_like` 先把所有位置填成 `ignore_label`，只有掩码命中的位置才查表覆盖——与原 if/else 分支完全等价，但分支从"每元素一次"变成"一次全量掩码"
2. **查表向量化**：`map_arr[labels[valid_mask]]` 是一次 C 级 gather（Fancy Indexing），所有元素的查表在一趟内存遍历内完成
3. **循环不变量外提**：`map_arr` 的选择从每元素一次提到函数入口一次

**注意事项**：
- `np.full_like` 继承输入 dtype；若映射值可能超出 labels 的 dtype 范围（如 uint8 标签、映射值 > 255），改用 `np.full(labels.shape, self.ignore_label, dtype=map_arr.dtype)`
- 原 `np.vectorize` 未指定 `otypes` 时，输出 dtype 由**第一个元素**的返回类型推断（首个元素越界返回 `ignore_label`、有效则返回 `map_arr` 的 dtype，两种路径推断结果不同），存在静默截断风险；显式构造输出数组后此隐患一并消除
- 该模式可泛化：任何 `np.vectorize` / `np.frompyfunc` 包裹的"逐元素查表 + 范围判断"，都应改写为"预填充 + 掩码 + Fancy Indexing"。GPU 训练时此类开销常被 x86 CPU 余量掩盖，NPU 集群的 ARM CPU 上是 DataLoader 阻塞的高频来源

---

### 案例 4.7：`np.lexsort` 三维坐标多键排序 — 合并为一维索引后单趟 `argsort`

> **严重度：🟡 P1 重要** | **预估收益：排序部分约 2-3x（多趟稳定排序 → 1 趟 1D argsort），叠加消除多余拼接拷贝；单样本节省几十-上百 ms（理论分析值）**

**问题代码**：
```python
#  反模式：多键 lexsort 联合排序 + 先拼接大数组再整行重排
def voxel_label_from_points(points, anno_labels, seg_range, grid_size, ignore_label):
    #  点云坐标 clip 进视野范围后换算为体素索引 grid_ind [N, 3]（int32，取值 [0, grid_size)）
    points_temp = np.clip(points[:, 0:3], seg_range[0:3], seg_range[3:])
    intervals = (seg_range[3:] - seg_range[0:3]) / grid_size
    intervals += 1e-6  #  in case of over bounding
    grid_ind = np.floor((points_temp - seg_range[0:3]) / intervals).astype(np.int32)

    processed_label = np.ones(grid_size, dtype=np.uint8) * ignore_label
    #  先拼接大数组，再按排序结果整行重排：拼接 + 重排各一次全量拷贝
    label_voxel_pair = np.concatenate([grid_ind, anno_labels], axis=1)
    #  np.lexsort 需要对三个键（X, Y, Z）逐键联合排序，计算量较大
    label_voxel_pair = label_voxel_pair[
        np.lexsort((grid_ind[:, 0], grid_ind[:, 1], grid_ind[:, 2])), :
    ]
    processed_label = nb_voxel_fill(processed_label, label_voxel_pair)
    return grid_ind, processed_label
```

**根因**：
- `np.lexsort((x, y, z))` 的排序语义是"z 为主键、y 次之、x 最后"，实现上需要对多个键**逐键执行稳定间接排序**（3 个键 ≈ 3 趟 argsort + 排序间的置换传递），计算量约为单键 `argsort` 的 3 倍
- 3 个键还是 `grid_ind[:, k]` 的**列切片（跨步内存）**，每趟排序的访存都不连续，进一步拉大与连续 1D 数组排序的差距
- 排序前先 `np.concatenate([grid_ind, anno_labels])` 把大数组拼好再整行重排：拼接一次全量拷贝 + fancy-index 重排再一次全量拷贝，而排序键其实只占其中 3 列

**修复方案**：
```python
def voxel_label_from_points(points, anno_labels, seg_range, grid_size, ignore_label):
    #  ... grid_ind 的计算保持不变 ...
    grid_ind = np.floor((points_temp - seg_range[0:3]) / intervals).astype(np.int32)

    #  --- 优化开始 ---

    #  1. 初始化输出（顺带用 np.full 替代 np.ones * ignore_label：省一次全量乘法）
    processed_label = np.full(grid_size, ignore_label, dtype=np.uint8)

    #  2. 把 (z, y, x) 字典序编码为一维扁平索引：z·(X·Y) + y·X + x
    #     与 lexsort((x, y, z)) 的"先按 z、再按 y、再按 x"排序顺序完全等价
    flatten_inds = (
        grid_ind[:, 2] * (grid_size[0] * grid_size[1])
        + grid_ind[:, 1] * grid_size[0]
        + grid_ind[:, 0]
    )

    #  3. 单趟 1D argsort 替代多键 lexsort（同体素并列顺序敏感时用 kind='stable'）
    sort_inds = np.argsort(flatten_inds)

    #  4. 分别重排两个数组，避免"先拼接大数组再整行重排"的多余拷贝
    grid_ind_sorted = grid_ind[sort_inds]
    anno_labels_sorted = anno_labels[sort_inds]

    #  5. 仅当下游接口必须接收拼接数组时才 concatenate
    label_voxel_pair = np.concatenate([grid_ind_sorted, anno_labels_sorted], axis=1)

    #  --- 优化结束 ---

    processed_label = nb_voxel_fill(processed_label, label_voxel_pair)
    return grid_ind, processed_label
```

**等价性说明**（一维编码为何与 lexsort 排序等价）：
- `lexsort((x, y, z))`：主键 z → 次键 y → 末键 x，即按 (z, y, x) 字典序排序
- `flatten = z·(X·Y) + y·X + x`（X/Y/Z 为各维 grid_size）把 (z, y, x) 字典序**单调映射**成一维整数序：z 不同时乘积项主导；z 相同时由 `y·X` 项分高低；y 也相同时退化为直接比 x
- 前提是各维索引都落在 `[0, grid_size)` 内——只有索引有界，跨维"进位"才不会破坏字典序

**注意事项**：
1. **一维编码要求索引有界**：必须保证 `0 ≤ grid_ind[:, k] < grid_size[k]`。本例 grid_ind 由 `np.clip` + `floor` 生成，天然有界；若上游不能保证，先 clip 或显式校验，否则跨维进位会导致排序顺序错误甚至索引碰撞（不同体素编码出相同 flatten 值）
2. **int32 溢出**：flatten 相乘可能溢出 int32（总格数 X·Y·Z > 2³¹ 时，如 4096×4096×256）。大网格先把 grid_ind 转 int64 再编码
3. **同体素多点的并列稳定性**：多个点落入同一体素时 flatten 值相同。`np.lexsort` 是稳定排序（并列保持原始顺序），而 `np.argsort` 默认 quicksort **不稳定**。若下游对同体素点的先后顺序敏感（如"后写覆盖先写"的填充语义），必须用 `np.argsort(flatten_inds, kind='stable')`（整数类型走基数排序，同样快）

---

### 案例 4.8：每样本热点纯 Python 循环 — `numba.jit(nopython=True)` 编译加速

> **严重度：🔴 P0 关键** | **预估收益：视循环规模（10 万-100 万点/样本的逐点循环：百 ms-秒级 → 亚 ms-毫秒级，快 100-1000x；理论分析值）**

**问题代码**：
```python
#  反模式：N 个点 = N 次解释执行，每次迭代含 numpy 标量装箱/拆箱
def voxel_fill(processed_label, label_voxel_pair):
    for i in range(label_voxel_pair.shape[0]):
        x = label_voxel_pair[i, 0]
        y = label_voxel_pair[i, 1]
        z = label_voxel_pair[i, 2]
        label = label_voxel_pair[i, 3]
        processed_label[x, y, z] = label   #  多维标量赋值：拆箱 + 维度分派
    return processed_label
```

**根因**：
- 每次迭代都完整走一遍解释器：`label_voxel_pair[i, k]` 生成 numpy 标量对象（装箱）→ Python 字节码执行 → `processed_label[x, y, z] = label` 多维标量赋值（拆箱 + 索引分派），单迭代 ~1-2μs
- 10 万点 = 0.1-0.2s/样本，100 万点 = 1-2s/样本；循环体存在数据依赖时无法直接 numpy 向量化，纯 Python 解释执行成为下限

**修复方案**：
```python
import numba as nb

#  nopython=True：强制编译为原生机器码，编译失败直接报错（禁止静默退回 object 模式）
#  cache=True：编译产物落盘，DataLoader worker 重 fork 后直接加载，免去每个 worker 重复编译
@nb.jit(nopython=True, cache=True)
def nb_voxel_fill(processed_label, label_voxel_pair):
    for i in range(label_voxel_pair.shape[0]):
        x = label_voxel_pair[i, 0]
        y = label_voxel_pair[i, 1]
        z = label_voxel_pair[i, 2]
        label = label_voxel_pair[i, 3]
        processed_label[x, y, z] = label
    return processed_label
```

**注意事项**（numba 在 DataLoader 中落地的关键点）：
1. **`nopython=True` 必须显式写**：旧版 numba 默认在编译失败时静默退回 object 模式（比不 jit 更慢且问题被隐藏）；显式声明让失败直接报错。numba ≥ 0.59 已移除 object 回退，`@nb.njit` 为等价简写，老环境仍需注意
2. **`cache=True` 对多进程 worker 至关重要**：JIT 编译产物默认只存在于当前进程内存，而 DataLoader 每个 worker 是独立进程——**每个 worker 首次调用都要重新编译一次**（~0.1-1s/worker），epoch 重建 worker 时再次发生。`cache=True` 把编译结果缓存到 `__pycache__`，重 fork 后直接加载；或配合 `persistent_workers=True`（案例 7.34）让 worker 常驻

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

> **严重度：🟢 P2 一般** | **预估收益：< 1%**（某多视角视频生成模型 推理实测：零风险边际优化，叠加可观）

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

### 案例 5.4：去掉冗余 `clone()` — 一次完整内存拷贝 + 一个核

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（含峰值显存下降，缓解分配器碎片压力）

**通俗版**：`clone()` = 一次完整内存拷贝 + 一个核。很多人为了"保险"到处加 clone，其实只有**后续要做 inplace 修改且不能影响原张量**时才需要。

**案例 1：删掉"保险式"拷贝**
```python
# 反例
x = x.clone()
y = x.relu()

# 正例：relu 返回新张量，不改 x，clone 纯属多余
y = x.relu()
```

**案例 2：真需要 clone 的场景（不能删）**
```python
grad_sum = grad.clone()      # 后面要 inplace 累加，必须隔离
buf.copy_(src)               # copy_ 要求存储不重叠
```

**案例 3：contiguous 也要审查**
```python
# 反例：transpose 后习惯性 contiguous
x = x.transpose(1, 2).contiguous()

# 正例：若下游 matmul 能直接吃 strided 布局，去掉 contiguous
# （只在确实被算子要求连续内存时才 contiguous）
```

> 与案例 5.2「频繁冗余 contiguous()」同向：先确认下游算子是否真的要求连续内存，再决定是否调用。

**根因**：
- `clone()` = 分配新内存 + 一次全量数据拷贝 + 一次 kernel launch
- 训练热路径中峰值显存瞬间翻倍，持续制造大块分配/释放，加剧分配器碎片（与 03 显存优化 skill 互补）

**排查方法**：全局搜 `clone()` / `contiguous()` / `cpu()`，逐个问："这一步删掉，原张量是否会被意外改写"。

---

### 案例 5.5：减少 slice / cat — 中间张量、小核与内存不连续

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（cat 出现频次高、层数深时可达 5%）

**通俗版**：`cat` 和 `slice` 本身不贵，但**频繁使用会制造一堆中间张量 + 一堆小核 + 破坏内存连续性**，导致后续算子吃不到连续内存、带宽白白浪费。

**案例 1：QKV 一次大线性**
```python
# 反例：分开算再拼
q = linear_q(x); k = linear_k(x); v = linear_v(x)
qkv = torch.cat([q, k, v], dim=-1)

# 正例：一次大线性 + 切分（大 GEMM 效率更高，且只需一次分配）
qkv = linear_qkv(x)
q, k, v = qkv.chunk(3, dim=-1)
```

**案例 2：KV Cache 预分配 buffer**
```python
# 反例：反复 cat 造序列
seq = torch.cat([prefix, new_tok, suffix], dim=1)   # 每步一次全量拷贝

# 正例：预分配连续 buffer，写入指定偏移
buf[:, pos:pos + L, :] = new_tok                     # 原地写，零 cat
```

**案例 3：多分支结果合并**
```python
# 反例：分支里各自 cat
res = torch.cat([a[:, :d], b[:, :d]], dim=-1)

# 正例：预分配输出张量 + 切片写入
out = torch.empty(B, 2 * d, device=x.device)
out[:, :d] = a[:, :d]; out[:, d:] = b[:, :d]
```

**根因**：
- `torch.cat` 每次新分配输出并把每个分片全量拷贝；`slice` 产生非连续 view，下游可能再触发隐式 contiguous 拷贝（见 5.1）
- 多个小 GEMM/小核 launch 开销叠加；合并为一次大 GEMM 同向受益（见 6.1 矩阵拼接减少 kernel launch）

---

### 案例 5.6：耗时较大的 transpose — 根据前后调用关系调整消减

> **严重度：🟡 P1 重要** | **预估收益：视张量规模与频次（大张量单次物化 ms 级，按层 × 步放大后整网 2-5%；理论分析值）**

**通俗版**：`transpose` / `permute` 本身只改 stride 元数据、不搬数据，是"免费"的；贵的是它引发的**物化**——后续算子要求连续（或特定排布）内存时，框架/adapter 插入 Transpose / TransData / contiguous 算子做一次全量 HBM 读写。所以 profiling 里看到耗时靠前的 transpose 时，不要孤立地优化这一个算子：**展开它的前后调用链**，回答三个问题——① 前后是否各有一个转置相互抵消？② 前一个算子（生产者）能否直接产出目标布局？③ 后一个算子（消费者）能否接受当前布局？要消减的是"布局在数据流中的流转路径"，不是这一个算子本身。

**排查方法**：
```bash
# 1. Ascend Profiler 的 op_statistic.csv 按总耗时排序，
#    Transpose / TransData / Contiguous 等纯数据搬运算子进前列即为候选
# 2. 对每个热点 transpose 定位代码位置，向上看 2~3 个生产者算子、向下看 2~3 个消费者算子
# 3. 逐一回答上面的三个问题，命中任意一条即有消减空间
```

**根因**：
- NPU 算子普遍要求连续（或特定排布）输入：`permute` 后的非连续 tensor 一旦进入 matmul、`view`、卷积等布局敏感算子，就被物化为一次全量拷贝（同案例 5.1；adapter 检测到非连续输入也会插入显式转换，同案例 3.10）
- 转置多是"局部正确"的产物：每段代码只保证自己这段正确，布局在段与段之间来回切换，物化次数按转换点数量累计，再被层数 × 步数放大

**消减手法**：

**手法 1：抵消链删除（A→B→A）**——转过去又转回来、中间只有布局无关操作时，一对全删（同类 reshape 抵消链见案例 7.30）：

```python
# 反例：两次 transpose 相互抵消，中间只有逐元素操作（GELU/scale/dropout 对两种布局语义等价）
x = x.transpose(1, 2)      # [B, C, N] → [B, N, C]   ← 热点 transpose
x = F.gelu(x)
x = x.transpose(1, 2)      # [B, N, C] → [B, C, N]   ← 与上一条抵消

# 正例：一对 transpose 全删
x = F.gelu(x)
```
注：逐元素操作语义上布局无关，但 NPU 上对非连续输入仍可能插入 TransData——这对转置是纯开销，删除后中间算子直接在连续内存上执行。

**手法 2：转换上提（循环外 / 数据流边界一次转齐）**——布局与循环变量无关却在循环内每轮转，或每个消费者前各转一次；上提到入口一次转齐、整段统一布局流转（同案例 5.3 循环不变量外提、案例 3.10 的"全链路统一布局、只在边界转换一次"思路）：

```python
# 反例：循环体内每轮转一次（下游布局敏感算子每轮物化）
for step in range(T):
    feats_t = feats.transpose(1, 2)      # [B, C, N] → [B, N, C]
    out = model(feats_t)

# 正例：循环外一次转齐，循环内全程保持目标布局，物化 T 次 → 1 次
feats = feats.transpose(1, 2).contiguous()
for step in range(T):
    out = model(feats)
```

**注意事项**：
1. 删除抵消链前确认中间操作确实布局无关：matmul / `view` / 卷积对布局敏感，可能改走不同 kernel 路径（案例 5.1）
2. 每处改写用 `torch.allclose` 对比前后输出；布局调整伴随求和顺序变化时，fp32 容差一般 1e-6 内
3. 与案例 5.4（transpose 后习惯性 contiguous）、案例 7.30（reshape 抵消链）同向：全局搜 `transpose(` / `permute(`，沿数据流画一遍布局流转图，**转换点数量就是可消减空间**

---

## 六、小 Tensor + 高 Kernel Launch 开销

> NPU 的 Kernel Launch 开销比 GPU 更显著，对小 tensor 的频繁操作会导致严重的性能问题。

### 案例 6.1：`nn.Sequential` 对小 tensor 逐个调用子模块

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（Sequential 热点 1.4s）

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
- 1.4s 的 Sequential 热点中，大量时间花在 Kernel Launch 和同步等待上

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

> **严重度：🔴 P0 关键** | **预估收益：5-8%**（92 次 D2H/H2D 完全阻塞流水线）

**问题代码**：
```python
# 反模式：for 循环内逐次 D2H/H2D，共 92 次
for i in range(N):
    data_cpu = tensor[i].cpu()        # D2H
    processed = some_op(data_cpu)
    tensor[i] = processed.to('npu')   # H2D
```

**根因**：
- for 循环 × D2H/H2D → N×2 次设备同步
- 92 次 D2H/H2D → 完全阻塞 NPU 流水线

**修复方案**：
```python
# 方案：一次性批量 D2H，处理完再批量 H2D
data_cpu = tensor.cpu()            # 1 次 D2H
processed = batch_op(data_cpu)
tensor[:] = processed.to('npu')    # 1 次 H2D
```

---

### 案例 6.4：合并多个 slice 取值 — 多次独立切片合成一次取值

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（消除多次独立索引核与临时张量分配，切片维度多、调用频繁时收益更明显）

**问题代码**：
```python
# 反模式 A：连续切片逐个取值再求和 —— 3 次索引核 + 3 次临时张量
a = x[:, 0, :]      # kernel 1
b = x[:, 1, :]      # kernel 2
c = x[:, 2, :]      # kernel 3
y = a + b + c

# 反模式 B：非连续索引逐个 slice
y0 = x[:, 0, :]
y2 = x[:, 2, :]
y5 = x[:, 5, :]

# 反模式 C：分别切 q 的前后段
q0 = q[:, :h1]
q1 = q[:, h1:]
```

**根因**：
- `x[:, 0, :]`、`x[:, 1, :]`、`x[:, 2, :]` 每次都是独立的索引操作，各下发一个小 kernel、各分配一个临时张量。NPU 上小 kernel launch 开销显著，大量小切片叠加产生可观的 Free Time。
- 非连续索引（如取第 0、2、5 列）逐个 slice 更浪费：每次都要计算 stride、下发索引核、分配输出。
- 分别切前后段产生两个独立视图，多一次 split 开销。

**修复方案**：
```python
# 修复 A：连续切片一次取完 + 一次归约
y = x[:, :3, :].sum(dim=1)          # 一次取 + 一次归约

# 修复 B：非连续索引用 index_select 一次完成
idx = torch.tensor([0, 2, 5], device=x.device)
y = x.index_select(1, idx)          # 一次索引核替代 3 次 slice

# 修复 C：子区间用 split 复用同一张量
q0, q1 = q.split([h1, q.size(1) - h1], dim=1)
```

**注意**：
1. 连续切片用 `x[:, :n, :]` 一次取完，配合 `.sum()` / `.mean()` 等归约操作一步到位。
2. 非连续索引必须用 `index_select`，`index` 需为一维 int64 张量且与 `x` 同设备。
3. `split` 返回的视图共享原张量存储，不产生额外拷贝，但修改视图会影响原张量。

---

### 案例 6.5：for 循环逐层小变换未合并 — 每次迭代下发一个小算子

> **严重度：🟡 P1 重要** | **预估收益：3-8%**（消除 N 次 kernel launch overhead，层数多、单层计算量小时收益更明显）

**问题代码**：
```python
# 反模式：逐层调用子模块，每次迭代下发一个小算子
for m in modules:
    x = m(x)
# N 个模块 = N 次 kernel launch，launch overhead 占比极高，NPU 吃不饱
```

**根因**：
- 循环体每次迭代都下发一个小算子，启动开销（launch overhead）占比极高，且 NPU 吃不饱。每次 kernel launch 都有固定的 Host 侧开销（参数解析、命令下发、流同步），当单层计算量小时，launch overhead 可能超过计算本身。
- 层数越多（如 Transformer 的几十层），累积的 launch overhead 越可观，直接表现为 Device 侧 Free Time 占比高。

**修复方案**：
```python
# 修复 A：能合并权重的合并（如连续 Linear 合并为更大 GEMM）
# 将多个连续的 nn.Linear(in, mid) + nn.Linear(mid, out) 合并为单个 nn.Linear(in, out)
fused_weight = w2 @ w1   # 离线合并
fused_bias = w2 @ b1 + b2
y = F.linear(x, fused_weight, fused_bias)   # 一次 GEMM 替代两次

# 修复 B：不能合并就用 torch.compile / 自定义融合算子
model = torch.compile(model)   # 让编译器自动融合连续的小算子

# 修复 C：实在合不掉的循环，重排成批处理 + 静态形状
# 或直接写成融合算子（Custom Op）
```

**注意**：
1. 合并权重仅适用于推理阶段（权重固定），训练时各层梯度独立不能合并。
2. `torch.compile` 在动态 shape 场景下可能触发重编译，需配合 shape 分档（见案例 7.28）使用。
3. 实在合不掉的循环（如变长 batch），考虑**重排成批处理 + 静态形状**，或直接写成融合算子。

---

### 案例 6.6：优化器未启用批量多张量（`foreach=True` / `fused=True`） — 逐参数下发小 kernel

> **严重度：🟡 P1 重要** | **预估收益：2-5%**（将 N 次 kernel launch 压缩为常数次；模型参数张量越多收益越明显，大模型上百个 parameter group 时收益更可观）

**问题代码**：
```python
# 反模式 A：默认 optimizer.step() 逐参数更新 —— 每个 param tensor 一组小 kernel
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
# model 有 N 个 parameter tensors → optimizer.step() 内部:
#   for p in params:
#       p.data -= lr * (corrected_m / (sqrt(corrected_v) + eps) + wd * p.data)
# 每个参数涉及 4-5 个 element-wise 算子 → N × 5 次小 kernel launch

# 反模式 B：显式关闭 foreach（某些老代码迁移时手动设置）
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False)

# 反模式 C：逐参数组单独创建 optimizer，无法批量
opt1 = torch.optim.SGD(head.parameters(), lr=1e-3)
opt2 = torch.optim.SGD(backbone.parameters(), lr=1e-4)
# 两个 optimizer 各自 step()，foreach 无法跨 optimizer 批处理
```

**根因**：
- 默认模式下，`optimizer.step()` 内部对每个 parameter tensor 逐个执行更新计算（如 AdamW 的一阶矩、二阶矩、偏差校正、权重衰减、参数更新共 4-5 个 element-wise 算子）。N 个参数张量 = N × 5 次小 kernel launch，每次 launch 有固定的 Host 侧开销（参数解析、命令下发、流同步）。
- 大模型（如 Transformer）有上百个 parameter tensors（每层 weight + bias），`optimizer.step()` 的 kernel launch overhead 可达毫秒级，在 NPU 上表现为 Device 侧 Free Time。
- 逐参数组单独创建 optimizer 时，`foreach` 无法跨 optimizer 实例批处理，收益被拆分。

**修复方案**：
```python
# 修复 A：开启 foreach=True —— 用多张量算子（torch._foreach_*）一次处理所有参数
# N × 5 次 kernel launch → 5 次 foreach kernel launch（与 N 无关）
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)

# 修复 B：fused=True（GPU 上更优，将每个参数的全部更新数学融合为单个 kernel）
# 注意：fused=True 依赖 CUDA Triton 实现，NPU 上可能不支持，需验证
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)  # GPU 推荐

# 修复 C：NPU 推荐配置 —— foreach=True（基于标准 torch._foreach_* 算子，设备无关）
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=True)

# 修复 D：多参数组合并为一个 optimizer，让 foreach 跨组批处理
# 将需要不同 lr 的参数分组，但放在同一个 optimizer 实例中
optimizer = torch.optim.AdamW([
    {"params": backbone.parameters(), "lr": 1e-4},
    {"params": head.parameters(),     "lr": 1e-3},
], foreach=True)
```

**`foreach` vs `fused` 对比**：

| 参数 | 机制 | kernel 数 | 设备兼容性 | 适用场景 |
|------|------|----------|-----------|---------|
| 默认（均不设） | 逐参数循环，每参数多次 element-wise 算子 | N × M（M≈4-5） | 全设备 | 兼容性最高，性能最差 |
| `foreach=True` | 多张量算子（`torch._foreach_*`）跨参数批处理 | M（常数，与 N 无关） | **NPU / GPU 通用** | NPU 首选 |
| `fused=True` | 单参数内全部数学融合为 1 个 kernel | N（每参数 1 kernel，但单 kernel 更高效） | **仅 GPU（CUDA Triton）** | GPU 极致优化 |

**注意**：
1. `foreach=True` 和 `fused=True` **不能同时生效**：同时设置时 `fused` 优先（若设备支持），不支持则回退到 `foreach`，再不支持回退到默认逐参数循环。
2. **NPU 兼容性**：`fused=True` 依赖 CUDA Triton 生成融合 kernel，Ascend NPU 上大概率不支持（会静默回退到 foreach 或默认）。NPU 上推荐显式设置 `foreach=True`。
3. **精度对齐**：`foreach` 和 `fused` 的数学实现与默认逐参数路径在浮点累加顺序上可能存在微小差异，分布式训练或精度敏感场景需做对齐验证。
4. **动态图 / 自定义 optimizer**：自定义 optimizer 的 `step()` 方法不会自动受益于 `foreach` / `fused`，需手动实现多张量版本（调用 `torch._foreach_add_` 等）。
5. **参数组合并**：多个独立 optimizer 实例无法跨实例批处理。尽量将不同学习率的参数组放入同一个 optimizer 的 `param_groups` 中，让 `foreach` 一次性覆盖所有参数。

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
zs = polyline["z"]
if isinstance(zs, (list, tuple)):
    seg["z"] = list(zs[start:end])
else:
    seg["z"] = zs[start:end].tolist() if hasattr(zs, "tolist") else list(zs[start:end])
```

**修复方案**：
```python
# 统一 numpy 处理，去掉四分支判断
zs_arr = np.atleast_1d(np.asarray(polyline["z"], dtype=np.float64))
if zs_arr.size == 1 and n > 1:
    zs_arr = np.full(n, float(zs_arr[0]))
seg["z"] = zs_arr[start:end].tolist()
```

---

### 案例 7.5：DataLoader worker 慢处理 + round-robin 顺序消费阻塞 → 周期性冲高

> **严重度：🔴 P0 关键** | **预估收益：11-17%**（消除周期性 17-25s 冲高）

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
| `DepthLabelTaskA` | 5.2s | `dataset_module/` 下深度图生成 |
| `get_labels_for_batch` | 2.2s | `data_loading.py` 标签 JSON 读取 |
| `DepthLabelTaskB` | 1.6s | `dataset_module/` 下深度图生成 |

**性能影响**：
- 简单 batch 处理 ~7-9s，复杂 batch ~17-23s
- 每次慢 worker 阻塞导致 step 耗时冲高到 17-25s
- 周期性严格 = num_workers

**修复方案**：
```python
# 方案 A（短期）：增加 num_workers，拉长周期
# workers_per_gpu: 4 → 8，周期从 4步 → 8步

# 方案 B（短期）：增大 prefetch_factor，稀释单次冲高幅度
# prefetch_factor: 2 → 4~8，但不能消除周期性

# 方案 C（治本）：优化慢 worker 函数，使所有 worker 处理速度均匀
# - DepthLabelTaskA: 5.2s → < 2.3s（numba/numpy向量化/预缓存mask）
# - get_labels_for_batch: 2.2s → < 0.6s（预计算 & 缓存，见案例 4.2）
# - DepthLabelTaskB: 1.6s → < 0.6s
# 当所有 worker 单样本处理 < 4.6s → 无慢 worker → 周期性彻底消失
```

---

### 案例 7.6：`pre_filter` 中 `shapely` Point 批量构造缺失 → 复杂数据下耗时暴涨

> **严重度：🔴 P0 关键** | **预估收益：9-12%**（2.03s → 0.23-0.46s，快 4-8x）

**问题现象**：
- 训练 100~200 步区间出现冲高
- `pre_filter` 平均 2.03s，最慢 3.29s
- 与 `curves × polylines` 数据规模强相关（curves≈400+、polylines≈55+ 时达 1.6-2.0s）

**问题代码（两处）**：

```python
# 反模式 1：逐点构造 Point + contains()
for i in range(len(polyline["x"])):
    if valid_zone.contains(Point(polyline["x"][i], polyline["y"][i])):
        ...
# 8000 个 Point 构造 + contains() × 46μs ≈ 368ms → 实际 1.46s（循环开销叠加）

# 反模式 2：list comprehension 逐个构造 Point 对象
point_geoms = [Point(p["x"], p["y"]) for p in points]       # polyline type A
point_geoms = [Point(x, y) for x, y in zip(xs, ys)]         # polyline type B
# 400 条折线 × 20 点/线 = 8000 个 Point 对象分配 → 300-430ms
```

**根因**：
- 每次 `Point(x, y)` 分配一个 Python 对象 + 调用 Shapely C API
- `valid_zone.contains()` 每次独立调用，无空间索引预处理
- 复杂数据（400+ 条折线）下耗时线性增长

**修复方案**：
```python
# 方案 1：shapely.points() 批量构造 + prepared.prep 空间索引
from shapely import prepared, points as shapely_points

# 批量构造 Point（比 list comp 快 50-100x）
xs = np.asarray(polyline["x"], dtype=np.float64)
ys = np.asarray(polyline["y"], dtype=np.float64)
pts = shapely_points(np.column_stack([xs, ys]))

# 预计算空间索引（让每次 contains 快 10-30x）
prep_zone = prepared.prep(valid_zone)
mask = np.asarray([prep_zone.contains(p) for p in pts], dtype=bool)

# 方案 2：update_intersection_info 同样改造
_coords = np.asarray([[p["x"], p["y"]] for p in points], dtype=np.float64)
point_geoms = _shapely.points(_coords)  # 向量化批量构造
```

**预期效果**：

| 阶段 | 优化前 | 优化后 | 提速 |
|------|--------|--------|------|
| `process_junction_info` | 1.46s | ~0.12-0.35s | 4-12x |
| `update_intersection_info` | 0.57s | ~0.1s | 5-6x |
| **total** | **2.03s** | **~0.23-0.46s** | **4-8x** |

---

### 案例 7.7：STRtree 构建了但未使用 — 逐点逐多边形线性扫描

> **严重度：🟡 P1 重要** | **预估收益：3-5%**（O(L×P×I) → O((L×P+I)log I)）

**问题代码**：
```python
# 反模式：构建了 STRtree，但查询时仍用双重循环
tree = STRtree(intersection_polygons)  # ← 构建了但没用！

for seg_a in seg_info_a:
    points = seg_a["points"]
    for point in points:
        point_obj = Point(point["x"], point["y"])       # 逐点构造 Point
        for polygon in intersection_polygons:            # ← 线性扫描，没用 STRtree！
            if polygon.contains(point_obj):
                is_in_intersection_count += 1
                break

# polyline type B 同理
for i in range(len(seg_b["x"])):
    point_obj = Point(seg_b["x"][i], seg_b["y"][i])
    for polygon in intersection_polygons:                # ← 线性扫描
        if polygon.contains(point_obj):
            ...
```

**根因**：
- `STRtree` 提供 O((k+n) log k) 空间索引查询，但代码中构建了却未调用 `tree.query()`
- 退化为 O(L × P × I) 线性扫描（L=polylines, P=points/polyline, I=intersections）

**修复方案**：
```python
# 使用 STRtree.query() 批量查询
from shapely import points as shapely_points

for seg_a in seg_info_a:
    points = seg_a["points"]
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
- 该模式在 `map_pipeline.py` 中出现 **3 次**（三种车道类要素各一次）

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
- 该模式在 `map_pipeline.py` 中出现 **3 次**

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

### 案例 7.12：路网 逐节点/逐链路 contains + distance — 未向量化

> **严重度：🟡 P1 重要** | **预估收益：2-3%**（逐节点 → 批量构造 + 向量化）

**问题代码**：
```python
# 反模式 1：逐节点 contains
for map_node in map_node_list:
    point = Point(map_node["node_geom"])   # 逐节点构造 Point
    if bbox.contains(point):                          # 逐节点 contains
        hit_nodes.append(point)

# 反模式 2：逐链路 distance
for idx, map_link in enumerate(map_link_list):
    dis = min([
        ori_point.distance(clip_link)              # 逐链路 distance
        for clip_link in map_link["clip_links"]
    ])

# 反模式 3：逐中心线 distance
for polyline_info in polyline_infos:
    polyline = LineString(polyline_info.points[:, :2])
    if ori_point.distance(polyline) > 16:             # 逐线 distance
        continue
```

**修复方案**：
```python
# 方案：批量构造 + 向量化 contains/distance
# 节点过滤
node_coords = np.asarray([n["node_geom"] for n in map_node_list])
node_pts = shapely.points(node_coords)
mask = shapely.contains(bbox, node_pts)               # 向量化 contains

# 链路距离
polylines = [LineString(info.points[:, :2]) for info in polyline_infos]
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

### 案例 7.18：训练未启用 `pin_memory=True` — 额外内存拷贝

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

**注意**：`num_workers=0` 时 `pin_memory=True` 依然会在主进程内对 batch 做锁页，并非"无效"；但其收益场景是 `num_workers > 0` 的预取流水线——pin 线程与 worker 预取重叠，配合 `non_blocking=True` 才能把 H2D 拷贝藏进计算。单进程加载时 CPU 往往先成为瓶颈，锁页的增量收益不明显。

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
### 案例 7.26：torch.where + 索引赋值 替换为 masked_fill_

> **严重度：🟡 P1 重要** | **预估收益：2-4%**（省掉每步每层 [B, H, S, S] 的临时张量与反向额外一轮读写，显存收益常大于耗时收益）

**问题代码**：
```python
# attention score 计算：q @ k^T 之后、softmax 之前需要屏蔽无效位置
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
# scores.shape = [B, H, S, S]
# 反模式 A：torch.where —— 新建一个同形状输出张量
scores = torch.where(attn_mask, scores, torch.full_like(scores, float("-inf")))
# 反模式 B：布尔索引赋值 —— 底层走 index_put_ / scatter
scores[~attn_mask] = float("-inf")
# 反模式 C：乘性 mask 模拟 —— 反向可能产生 0 * inf = nan
scores = scores * attn_mask + (1 - attn_mask) * -1e9
attn = torch.softmax(scores, dim=-1)
```
**根因**：
- torch.where 是纯函数式算子：正向必须分配一个与 scores 同形状的 [B, H, S, S] 新张量，多一次完整 HBM 写入；反向还要再跑一次 where 把梯度按 mask 分流给两路输入，等于又一轮读写。
- scores[~attn_mask] = -inf 底层是 index_put_：bool mask 需先展开成线性索引（内部常伴随一次 nonzero 类扫描并分配索引张量），额外一次 pass + 额外显存；写入位置在内存中不连续，走 gather/scatter 语义，无法像 elementwise 那样充分向量化；反向退化为 index_add（scatter-add），比 elementwise 更贵。
**修复方案**：
```python
# 同一处 attention score 计算，仅改变 mask 的落法
scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
# 原地、单 kernel 覆盖：直接把无效位置填成 -inf
scores.masked_fill_(~attn_mask, float("-inf"))
attn = torch.softmax(scores, dim=-1)
```

---

### 案例 7.27：用布尔索引 `tensor[mask]` 做 masked 求和 — 触发 D2H 同步与 scatter 反向

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（消除每步的 host-device 同步与 gather/scatter 反向；在图模式 / `torch.compile` 下收益可放大到 5%+）

**问题代码**：
```python
import torch.nn.functional as F
# token 级交叉熵：只对有效 token 求均值（每 step 都要算）
ce = F.cross_entropy(
    logits.view(-1, vocab_size), labels.view(-1), reduction="none"
)                                        # [B*S]，fp32
loss_mask = (labels.view(-1) != -100)    # bool, [B*S]
# 反模式 A：布尔索引取出有效位置再求和
loss = ce[loss_mask].sum() / loss_mask.sum()
# 反模式 B：先 nonzero 取索引再 gather
idx = torch.nonzero(loss_mask).squeeze(-1)
loss = ce[idx].sum() / idx.numel()
# 反模式 C：把分母取回 host（额外一次显式同步）
loss = ce[loss_mask].sum() / int(loss_mask.sum())
```

**根因**：
- `ce[loss_mask]` 的输出形状是 `[num_valid]`，属于 **数据相关（data-dependent）的动态形状**。PyTorch 内部走 `nonzero` 路径：先在设备上统计 True 的个数 → 把这个 count 从设备拷回 host（**D2H 同步**）→ 才能分配输出张量 → 再做一次 gather。
- gather 是对不连续位置的读，走 gather/scatter 语义，无法像 elementwise 那样充分向量化；同时要多分配一个大小不定的中间张量，给显存分配器带来额外碎片压力。
- 反向是 `index_put_` / `index_add`（scatter-add），比 elementwise 的 broadcast 反向更贵；更麻烦的是 scatter-add 依赖原子加，**结果非确定性**，在大模型训练排查 loss 抖动、对齐 baseline 时会成为干扰项。
- `int(mask.sum())` / `.item()` 又引入一次显式同步，把前面可能残留的异步执行全部打断。

**修复方案**：
```python
# 同一处 token 级 loss 聚合，仅改变 masked 求和的落法
ce = F.cross_entropy(
    logits.view(-1, vocab_size), labels.view(-1), reduction="none"
)                                                    # [B*S]
loss_mask = (labels.view(-1) != -100).to(ce.dtype)   # 转为与 ce 同 dtype，[B*S]

# elementwise 相乘后再归约：形状固定为标量，无同步、无 gather
loss = (ce * loss_mask).sum() / loss_mask.sum().clamp(min=1)
```

**注意**：
1. **nan/inf 传播是改写时最容易踩的坑**：布尔索引是"剔除"语义，乘性 mask 是"置零"语义。`nan * 0 = nan`、`inf * 0 = nan`，如果被屏蔽位置本身含 nan/inf（如 `log(0)`），乘性写法会把它们带进 `sum()` 污染整批。此时先 sanitize 再乘：
   ```python
   ce = torch.nan_to_num(ce, nan=0.0, posinf=0.0, neginf=0.0)
   loss = (ce * loss_mask).sum() / loss_mask.sum().clamp(min=1)
   ```
   或改用 `torch.where(loss_mask.bool(), ce, torch.zeros_like(ce)).sum()`（保留 where 的语义安全，但仍有临时张量开销）。
2. **分母必须保护**：整批全是 pad 时 `mask.sum() == 0`，用 `.clamp(min=1)`（或 `min=1e-8`）避免除 0 产生 nan。
3. **显式转 dtype**：bool 与 fp32/bf16 相乘会触发类型提升，虽然结果正确，但会插入隐式 cast kernel。统一 `.to(ce.dtype)` 后再乘，可省掉一次 cast，也避免 bf16 训练下与 fp32 mask 混算的精度歧义。
4. **全程不要 `.item()`**：一旦写成 `/ int(mask.sum())` 或 `/ mask.sum().item()`，同步点又被引入，本次优化基本失效。需要打日志时，用 `.detach()` 后异步取回，或降低打印频率。

---

### 案例 7.28：变长序列未做 shape 分档 — 每步一个 shape，触发重编译与显存碎片

> **严重度：🟡 P1 重要** | **预估收益：3-10%**（eager 下主要来自显存碎片与算子 tuning 复用；配合图模式 / 静态图捕获后可放大到 10%+）

**问题代码**：
```python
# 反模式 A：pad 到 batch 内实际最长长度，S 每步都在变
def collate(batch):
    S = max(len(x) for x in batch)      # S ∈ [128, 4096]，取值近乎连续
    input_ids = pad_sequence(batch, S)   # [B, S_dynamic]
    attn_mask = make_attention_mask(batch, S)
    labels    = make_labels(batch, S)
    return input_ids, attn_mask, labels

loader = DataLoader(dataset, batch_size=32, collate_fn=collate, ...)

# 反模式 B：动态 shape 编译，每出现一个新 shape 触发一次重编译
model = torch.compile(model)            # 未约束 dynamic
for input_ids, attn_mask, labels in loader:
    loss = model(input_ids, attn_mask, labels=labels).loss
    loss.backward()
```

**根因**：
- 序列长度 `S` 在真实语料上近似连续分布，几千个 step 就会产生成百上千种 shape 组合。**每出现一种新 shape 就触发一次图重编译 / 一次算子 autotune / 一次新规格的 workspace 申请**，前几百步几乎每步都在编译，warmup 极慢，短训练与频繁重启场景被显著放大。
- 显存分配器碎片化：不同 `S` 反复申请/释放不同大小的 block，caching allocator 里堆积大量无法复用的碎片，`reserved` 远高于 `max_memory_allocated`，峰值显存被抬高，长序列下更容易提前 OOM。
- padding 到"batch 内实际最长"看似省算力，实际上把算力节省换成了 shape 不稳定，本末倒置——shape 稳定带来的编译复用与图捕获收益通常远大于那点 padding 浪费。

**修复方案**：
```python
# 档位按语料长度分布（P50/P90/P99 或 token 数覆盖最多的区间）选定，而非均匀分布
BUCKETS = (512, 1024, 2048, 4096)

def to_bucket(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return -1          # 超长样本：截断或单独立 dynamic 档

# 同一处 collate，仅把 S 从"实际最长"对齐到"固定档位"
def collate(batch):
    S = to_bucket(max(len(x) for x in batch))   # S 只可能取 4 个值
    input_ids = pad_sequence(batch, S)           # [B, 512|1024|2048|4096]
    attn_mask = make_attention_mask(batch, S)
    labels    = make_labels(batch, S)            # pad 位置置 -100
    return input_ids, attn_mask, labels

# 档位有限 → 编译产物可缓存复用 → shape 可静态化
model = torch.compile(model, dynamic=False)

for input_ids, attn_mask, labels in loader:
    loss = model(input_ids, attn_mask, labels=labels).loss
    loss.backward()
```

**注意**：
1. **档位粒度是核心 tradeoff**：档位太少 → padding 浪费算力；档位太多 → 编译缓存膨胀且静态图捕获数量上升。优先 2 的幂或 256 的整数倍。
2. **档位必须贴合真实数据分布**：先统计语料长度直方图，按分位数或"token 数覆盖贡献最大的区间"定档，均匀分布往往导致大档位样本稀疏、小档位 padding 严重。数据分布变化后（换数据集、换截断长度）要重新定档。
3. **padding 正确性必须同步**：本案例把 `S` 从"实际最长"抬到档位上界，多出来的位置是无效 token，`attention_mask` 与 `labels`（pad 置 `-100`）必须同步补齐，否则 pad 会参与 attention 与 loss。
4. **超长样本要有明确策略**：超出最大档位的样本，要么截断（会丢信息，需评估对效果的容忍度）、要么单独走 dynamic 档（接受该档不被编译/不被图捕获）、要么直接过滤。

---

### 案例 7.29：多维高级索引 `tensor[idx_grid]`

> **严重度：🟡 P1 重要** | **预估收益：2-8%**（消除隐式 flatten 与多余中间张量；embed 表大、索引量大的场景收益更明显，显存收益常大于耗时收益）

**问题代码**：
```python
# embedding 表中按当前 batch 的 token id 查表（每步前向都要做）
# W.shape = [V, D]，V=151936, D=4096
# input_ids.shape = [B, S]，input_ids 是 token id

# 反模式 A：直接多维索引（advanced indexing）
emb = W[input_ids]                          # -> [B, S, D]
# 反模式 B：多点索引，索引张量形状不一致，触发 broadcast
emb = W[row_ids, col_ids]                   # -> [B, S, D]，内部先 broadcast 再 gather
# 反模式 C：先 gather 再 reshape，多一次 view/copy
emb = W[input_ids].view(B, S, D)            # 若 W[input_ids] 非连续，view 退化为 copy
```

**根因**：
- `W[input_ids]` 是 **advanced indexing**，语义上等价于 `W.view(-1, D)[input_ids.reshape(-1)]`，但 PyTorch 内部会：先把 `input_ids` 展平成一维，再走 `index_select` 路径 gather，最后把结果 reshape 回 `[B, S, D]`。
- 高级索引天然返回**新分配的张量**，不会复用已有 buffer；索引形状变化（变长 batch、动态 `S`）时分配大小随之波动，加重 caching allocator 的碎片压力。
- `W[row_ids, col_ids]` 这类多点索引更贵：索引张量形状不一致时先 broadcast 到公共形状，再按该形状逐个 gather，索引元素数量被放大，且路径比单维 `index_select` 长得多。
- gather 是对**不连续位置**的读，无法像连续拷贝那样充分向量化；当 `D` 较大（如 4096/8192）时，单个索引元素要搬运的行宽很大，访存效率对 kernel 实现敏感，高级索引路径拿不到 `index_select` 那种针对大 `D` 的行拷贝优化。

**修复方案**：
```python
# 同一处 embedding 查表，仅把索引从多维改为 1D index_select
# W.shape = [V, D]，input_ids.shape = [B, S]

emb = torch.index_select(W, dim=0, index=input_ids.reshape(-1))   # -> [B*S, D]
emb = emb.view(B, S, D)                                            # 1D 结果天然连续
```

若输入已是一维（如 packed 序列、无 padding 的 1D token 流），可省掉 reshape 直接调用：

```python
# packed 输入：ids 本身是 [N]
emb = torch.index_select(W, 0, ids)      # -> [N, D]
```

**注意**：
1. `index_select` 的 `index` **必须是一维 int64/long 张量**，且必须在同一设备上。传入多维索引会直接报错，需先 `reshape(-1)`。
2. **`index_select` 不支持负索引**，越界会抛 runtime error。
3. `index_select` 返回的是**新张量**（按索引顺序复制出的行），与 `W` 不共享存储，
   输出需按 `[N, D]` 新分配一份，峰值内存占用与高级索引相当；但读写是逐行连续的整块拷贝，
   比高级索引的逐元素 gather 路径快得多——省的是访存效率，不是内存占用。

---

### 案例 7.30：循环内冗余 `reshape` — 同一步重复调用、循环外可完成、与 permute 相互抵消

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（减少每步多余的拷贝与 kernel 发射，大张量场景更明显）

**问题代码**：
```python
# 反模式 A：同一份张量在同一步里被 reshape 了两次，形状完全相同
for step, batch in enumerate(loader):
    logits = model(input_ids)                     # [B, S, V]
    ce = F.cross_entropy(
        logits.reshape(B * S, V),                 # reshape 1
        labels.reshape(B * S), reduction="none"
    )
    if step % log_interval == 0:
        pred = logits.reshape(B * S, V).argmax(-1)  # reshape 2：与 reshape 1 重复

# 反模式 B：形状与 step 无关，却在循环内每步 reshape
for step, batch in enumerate(loader):
    labels = batch["labels"].reshape(B * S)       # 每步重算，值只取决于 dataset
    mask   = batch["loss_mask"].reshape(B * S)    # 同上

# 反模式 C：reshape 与 permute 形成 A→B→A 的抵消链
q = qkv[:, :, :D]                                 # [B, S, H, D]
q = q.permute(0, 2, 1, 3).reshape(B, H, S, D)     # reshape 3
q = q.reshape(B, H, S, D).transpose(1, 2)         # 又 reshape 回 [B, H, S, D]，再换回原布局
```

**根因**：
- `reshape` 在输入非连续时退化为一次完整拷贝，`permute(...).reshape(...)` 尤其容易触发，拷贝量与张量大小成正比。
- 除拷贝外，每次调用还有独立的 kernel 发射与 stride 计算开销；在循环里按 "层数 × 步数" 放大。

**修复方案**：

```python
# 反模式 A —— 复用第一次的结果，**消除第二次调用**
for step, batch in enumerate(loader):
    logits = model(input_ids)
    logits_flat = logits.reshape(B * S, V)        # 只 reshape 一次
    ce = F.cross_entropy(logits_flat, labels.reshape(B * S), reduction="none")
    if step % log_interval == 0:
        pred = logits_flat.argmax(-1)             # 直接复用，消除 reshape 2
```

```python
# 反模式 B —— 在 **DataLoader 侧产出最终形状**，循环内一次都不调用
def collate(batch):
    return {
        "input_ids": pad_ids(batch),              # [B, S]
        "labels":    pad_labels(batch).reshape(-1),        # 直接产出 [B*S]
        "loss_mask": pad_mask(batch).reshape(-1).bool(),   # 直接产出 [B*S]
    }

for step, batch in enumerate(loader):
    ce = F.cross_entropy(logits_flat, batch["labels"], reduction="none")
    loss = (ce * batch["loss_mask"]).sum() / batch["loss_mask"].sum().clamp(min=1)
```

```python
# 反模式 C —— 抵消链直接删掉中间两次 reshape，保留最终要的布局
q = qkv[:, :, :D].transpose(1, 2)                 # [B, H, S, D]，reshape 全部消除
```

**注意**：
1. 复用 reshape 结果时，注意别对它做 in-place 修改，否则会污染同一份数据的其他使用者。
2. 移到 collate 的 reshape 只在样本级执行一次，但要确认 DataLoader 的 `num_workers` 与 `pin_memory` 配置同步生效，别把开销搬去主进程。
3. 消除抵消链前先确认 `transpose` 后的张量是否仍满足下游算子的连续性要求；若下游需要连续内存，只保留最后一次 `contiguous()`，不要恢复被删掉的 reshape。

---

### 案例 7.31：`torch.bincount` 的 `minlength` 未显式转为 int — 隐式同步与图编译失败

> **严重度：🟡 P1 重要** | **预估收益：1-3%**（消除每步的 host-device 同步，图模式下收益更明显）

**问题代码**：
```python
ids = labels.view(-1)
ids = ids[ids != -100]                       # 有效 token id，1D

# 反模式 A：minlength 传设备侧 0-d 张量，值需从设备上读回
counts = torch.bincount(ids, minlength=ids.max() + 1)

# 反模式 B：minlength 传 float，dtype 不合规
counts = torch.bincount(ids, minlength=float(vocab_size))

# 反模式 C：minlength 每步从张量重新构造
for step, batch in enumerate(loader):
    ids = batch["labels"].view(-1)
    ids = ids[ids != -100]
    counts = torch.bincount(ids, minlength=torch.tensor(vocab_size))
```

**根因**：
- `minlength` 要求是编译期整数常量。传 0-d 张量时需把设备上的值读回 host 才能确定输出长度，触发一次 D2H 同步，打断异步流水线。
- 传 float 会触发隐式类型转换，输出长度无法静态确定，图编译与静态图捕获失败。
- 循环内反复构造同一个值属于纯浪费。

**修复方案**：
```python
ids = labels.view(-1)
ids = ids[ids != -100]

# 修复 A：改为循环外已确定的 int 常量，不做设备侧求值
counts = torch.bincount(ids, minlength=vocab_size)

# 修复 B：显式转 int，dtype 合规
counts = torch.bincount(ids, minlength=int(vocab_size))

# 修复 C：循环外一次算好，循环内只传常量
vocab_size = int(torch.tensor(vocab_size).int())   # 循环外，落到 host 侧 Python int
for step, batch in enumerate(loader):
    ids = batch["labels"].view(-1)
    ids = ids[ids != -100]
    counts = torch.bincount(ids, minlength=vocab_size)
```

**注意**：
1. `bincount` 输入必须为非负整数张量，`-100` 这类哨兵值需先过滤。
2. `minlength` 决定输出长度，取 vocab 上界即可，过小会截断统计结果。
3. 转换放循环外，避免每步重复计算与同步。

---

### 案例 7.32：多维散射回写 — 索引展开到元素级、写回离散

> **严重度：🟡 P1 重要** | **预估收益：2-6%**（索引元素量按 `D` 倍缩小，写回从逐点变整块；MoE 每层每步都执行，收益按 `层数 × 步数` 放大）

**问题代码**：
```python
# MoE：把各专家算完的结果按 token 原位置散射回 hidden
# hidden.shape = [T, D]      out.shape = [E*C, D]
# flat_slot：每个 token 分到的目标行号，[E*C]      e_idx：专家号，[E*C]

# 反模式 A：索引 expand 到含 D 维，逐元素散射
row_idx = flat_slot.view(E * C, 1).expand(E * C, D)
col_idx = torch.arange(D).view(1, D).expand(E * C, D)
hidden[row_idx, col_idx] = out

# 反模式 B：index_put_ 传展开后的二维索引
row_idx = flat_slot.view(E * C, 1).expand(E * C, D)
col_idx = torch.arange(D).view(1, D).expand(E * C, D)
hidden.index_put_((row_idx, col_idx), out)

# 反模式 C：把多维索引 flatten 成一维后逐元素拷贝
flat_idx = (flat_slot.view(E * C, 1) * D + torch.arange(D).view(1, D)).reshape(-1)
hidden.view(-1).index_copy_(0, flat_idx, out.reshape(-1))
```

**根因**：
- 索引被 expand 到 `E*C × D`，**元素量放大 `D` 倍**（D=4096 时即数千倍），构造索引的开销远超写入本身。
- 逐元素散射每个位置只写 1 个元素，写回地址离散，无法利用 `D` 维的连续行拷贝。
- 反模式 C 的 `hidden.view(-1)` 在 `hidden` 非连续时退化为一次全尺寸拷贝。

**修复方案**：
```python
# 修复 A：索引不展开 D 维，按行整块散射
row_idx = flat_slot.view(E * C)
hidden[row_idx] = out

# 修复 B：index_put_ 只传一维行索引
row_idx = flat_slot.view(E * C)
hidden.index_put_((row_idx,), out)

# 修复 C：直接用一维 slot 在行维上做整块 index_copy_
hidden.index_copy_(0, flat_slot, out)
```

**注意**：
1. 索引只到"行"的粒度，`D` 维的连续性交给拷贝算子自己利用，不要展开。
2. `flat_slot` 需为 int64 且与 `hidden` 同设备。
3. `index_copy_` 要求 `source` 与 `self` 在**非 index 维度上形状一致**，改完确认 `out` 形状未变。

---

### 案例 7.33：DataPreprocessor 逐图预处理循环 — Python 循环 + 小 Kernel Launch 叠加

> **严重度：🟡 P1 重要** | **预估收益：3-8%**（消除 N×M 次 Python 循环 + 小 kernel launch，提升 NPU 批处理利用率）

**问题代码**：
```python
# 反模式：collate_data 中逐图调用 preprocess_img
for _batch_img in _batch_imgs:
    if img_dim == 3:  # 标准单视图
        _batch_img = self.preprocess_img(_batch_img)   # 逐图：通道转换 + float + 归一化
    elif img_dim == 4:  # 多视图（如 6 路相机）
        _batch_img = [
            self.preprocess_img(_img) for _img in _batch_img  # 嵌套逐图，N×M 次
        ]
        _batch_img = torch.stack(_batch_img, dim=0)
    batch_imgs.append(_batch_img)
```

**根因**：
- 每个 batch 中 N 张图像 × M 个视角 = N×M 次 Python 级迭代，每次独立执行通道转换、float 转换、归一化三个小 kernel
- NPU 上小 kernel launch 开销显著，大量小 tensor 操作无法充分利用 AI Core 向量化计算单元
- 多视图 4D 图像的嵌套循环使开销翻倍：`for _img in _batch_img: preprocess_img(_img)` 二级循环

**修复方案**：
```python
# 先堆叠后批处理，消除 Python 循环
def _batch_preprocess_imgs(self, _batch_imgs, img_dim):
    if img_dim == 3:
        stacked = torch.stack(_batch_imgs, dim=0)    # ① 先堆叠成大 tensor
        if self._channel_conversion:
            stacked = stacked[:, [2, 1, 0], ...]     # ② 批量通道转换 (BGR→RGB)
        stacked = stacked.float()                     # ③ 批量 float 转换
        if self._enable_normalize:
            stacked = (stacked - self.mean) / self.std  # ④ 批量归一化
        return [stacked[i] for i in range(stacked.shape[0])]

    elif img_dim == 4:
        num_views = _batch_imgs[0].shape[0]
        stacked = torch.cat(_batch_imgs, dim=0)       # 多视图拼接 (N×M, C, H, W)
        # ②③④ 同上批量处理
        reshaped = stacked.view(len(_batch_imgs), num_views, *stacked.shape[1:])
        return [reshaped[i] for i in range(reshaped.shape[0])]
```

**优化效果**：

| 维度 | 原始 | 优化后 |
|------|------|--------|
| Python 循环次数 | N（单视图）或 N×M（多视图） | 1 次 stack/cat |
| 算子调用次数 | N×M × 3（通道+float+归一化） | 1×3（批量执行） |
| NPU/GPU 利用率 | 低（大量小 kernel launch） | 高（单次大 tensor 操作） |

**配套优化**：
- `cast_data` 前置分离：新增 `cast_batch_data()` 在 `collate_data` 前完成数据搬运与 `pad_shape` 预计算，`collate_data_patch` 不再重复调用 `cast_data`
- 避免重复 collate：`simple_process_patch` 通过 `_already_collated` 标志跳过冗余 collate，直接复用预计算的 `batch_pad_shape`
- 安全补丁机制：`is_same_functions` 校验原始函数一致性后再替换，防止源码变更导致静默失败

---

### 案例 7.34：如何配置代码启用锁页内存（pin_memory）与持久化 worker（persistent_workers）

> **严重度：🟡 P1 重要** | **预估收益：1-3%（pin_memory）+ 1-2%（persistent_workers，epoch 多、worker 启动贵时收益更明显）**

**问题代码**：
```python
# 反模式 1：PyTorch 原生 DataLoader —— 两个开关都未开（默认 False）
loader = DataLoader(
    dataset,
    batch_size=8,
    num_workers=8,
    # pin_memory 默认 False：batch 留在可分页内存 → H2D 阻塞拷贝
    # persistent_workers 默认 False：每个 epoch 重新 fork/销毁全部 worker
    shuffle=True,
)

# 反模式 2：mmengine 配置同样未设置（train_dataloader 会原样透传给 torch DataLoader）
train_dataloader = dict(
    batch_size=6,
    num_workers=6,
    dataset=train_dataset,
    shuffle=True,
)
```

**根因**：
- **锁页内存**：普通（可分页）CPU 内存无法直接 DMA——驱动先把数据拷进一块临时
  pinned 缓冲，再 DMA 上卡，即"两次拷贝 + 同步阻塞"；`pin_memory=True` 让
  DataLoader 的 pin 线程直接把 collate 结果放入锁页内存，设备拷贝变为一次 DMA，
  配合 `non_blocking=True` 可与计算 overlap
- **持久化 worker**：默认每个 epoch 结束销毁全部 worker、下个 epoch 重新 fork——
  dataset 重 fork（COW 内存重分配）、文件句柄/page cache/进程内缓存全部冷启动；
  `persistent_workers=True` 让 worker 跨 epoch 常驻，只重建取数索引

**性能影响**：
- 未开 pin_memory：batch 越大、H2D 越频繁，双拷贝开销越显著（百 MB 级多传感器
  batch 单次可多花 5-15ms，且同步等待打断流水线）
- 未开 persistent_workers：每 epoch 损失 ≈ worker 启动时间 × num_workers（fork 大
  内存进程时可达秒级）+ 首若干 step 的缓存冷启动冲高

**修复方案（配置方法）**：
```python
# ① PyTorch 原生 DataLoader
loader = DataLoader(
    dataset,
    batch_size=8,
    num_workers=8,              # 两个开关共同的生效前提：必须 > 0
    pin_memory=True,            # 启用锁页内存
    persistent_workers=True,    # worker 跨 epoch 常驻
    prefetch_factor=2,          # 每 worker 预取 batch 数
)

# 训练侧配合非阻塞拷贝，锁页才发挥全部价值
for batch in loader:
    batch = batch.to('npu:0', non_blocking=True)   # pinned 源 → 真异步 DMA
```

```python
# ② mmengine Runner 配置（configs 中的 train_dataloader / val_dataloader / test_dataloader）
train_dataloader = dict(
    batch_size=6,
    num_workers=6,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
    dataset=train_dataset,
    shuffle=True,
)
# mmengine 的 build_dataloader 将未知键原样透传给 torch.utils.data.DataLoader，
# 无需改动任何框架代码
```

```python
# ③ 生效验证
#   锁页：CPU 侧观察 pinned 内存增长（VmPin / Ascend 侧 host pinned 池），
#         或在 batch 上检查 tensor.is_pinned()
#   持久化：epoch 边界观察 worker PID 是否不变（ps），data_time 是否在
#           每个 epoch 首个 step 无冲高
```

**适用条件与注意事项**：
1. `num_workers=0` 时 `pin_memory` 依然会在主进程内对 batch 锁页，并非不生效；但其收益场景是
   `num_workers > 0` 的预取流水线——pin 线程与 worker 预取重叠，才有可隐藏的拷贝开销；
2. `persistent_workers=True` 与"**epoch 之间修改 dataset / 自定义 sampler 重置**"的
   逻辑冲突：worker 常驻后持有的是旧 dataset 状态，若在 resample hook（如每 epoch
   调整采样比例的 Hook）中改写 dataset 属性，worker 不会感知 → 训练语义错误。
   此类仓库要么放弃该选项，要么把"改内容"改为"换 sampler epoch 计数"（torch 的
   persistent worker 支持 epoch-aware sampler 正常更新 shuffle 顺序）；
3. 锁页内存**不可 swap**、真实占用物理 RAM，驻留量 ≈ batch_bytes ×（num_workers ×
   prefetch_factor + 在途数），大 batch 多 worker 时需评估主机内存余量，避免挤压
   page cache 反而拖慢 IO；
4. 与 Skill 02 异步预取**正交叠加**：pin_memory 降低拷贝本身的开销，异步预取把拷贝
   挪出主线程，两者收益不冲突、可同时启用；
5. 调整 `num_workers`/`prefetch_factor` 后建议用 step 11~200 均值 + epoch 边界
   data_time 分布做 A/B，而不是只看稳态均值。

> 与案例 7.18（未使用 `pin_memory=True`）同源，本案例给出完整配置方法与 `persistent_workers` 注意事项。

---

## 八、GPU→NPU 迁移的算子改写与专用算子替换

> 前七章回答"代码哪里写错了"；本章回答"**同一份等价逻辑，在 NPU 上换一种写法更快**"。
> 这是 GPU 模型迁移到昇腾后最集中的一类优化：数学上完全等价，只是把执行单元从 cube 换成 vector、
> 把随机访存换成连续访存、把重复构造换成缓存、把 AI_CPU 回退换成 AI_Core 算子。
>
> **收益口径**：本章数字均为原文记录值（部分为实测、部分为预期）。标注"预期"的项未经整网复测，
> 落地时必须用 step 11~200 均值重新验证，不可直接当作结论引用。

### 8.0 九个方法速查

| # | 方法 | 触发信号 | 改写方向 | 原文收益 |
|---|------|---------|---------|---------|
| 8.1 | mask 预计算 | causal / padding mask 每层、每次 forward 重建 | 按 `seq_len` 缓存 + 定长分档复用 | 消除重复构造（层级×步数） |
| 8.2 | 预计算消除冗余同步 | profiler 中大量 `SynchronizeStream` / D2H-H2D | 不变索引/编码外提到初始化，延迟同步 | 同步 6024→849 次，172.6s→9.0s |
| 8.3 | `torch.matmul` → `mul + sum` | 小 shape matmul，右矩阵末维为 1 | reshape 交换末两维 + `mul` + `sum(-1)` | 提升 matmul 性能（原文未量化） |
| 8.4 | advanced indexing → mask 运算 | `tensor[mask]` 布尔索引、`tensor[idx_a, idx_b]` | `(mask.float() * tensor).sum()` 逐元素乘求和 | 规避 AI_CPU 回退 |
| 8.5 | Cast 优化 | forward 内 `x.float()` ↔ `.bfloat16()` 往返 | 全程 BF16，末尾再转 FP32 | 预期 3-5% |
| 8.6 | batchmatmul 优化 | `BatchMatMulV2` 耗时占比高、MAC 利用率 <5% | broadcast + `mul` + `reducesum(-2)` | 单算子 27ms；整网单步 430ms |
| 8.7 | 解三角矩阵专用算子替换 | `MatrixTriangularSolve` 走 `AI_CPU` | 直接替换为 `ad_driving.solve_triangular` | 1.05→0.7ms（33%）、70→16ms（77%） |
| 8.8 | SyncBatchNorm 统计量算子替换 | 训练中出现 `batch_norm_stats` / `all_gather`+`stack` / `batch_norm_gather_stats_with_counts` | `torch_npu.batch_norm_reduce` + `all_gather_into_tensor` + `torch_npu.batch_norm_gather_stats_update` | 理论估算 ~3.5x（未整网实测，见 8.8） |
| 8.9 | npu_fusion_attention 排布直通 | attention 走 `nn.MultiheadAttention` / 手写 matmul+softmax 的 BNSD 路径，QKV 前后多轮 reshape/transpose | 换 `torch_npu.npu_fusion_attention`，`input_layout` 选与上下游数据流一致的排布（BSH/SBH/BSND/BNSD） | attention 段融合单算子 + 进出转置全消（预期，未实测） |

判断顺序：**先看 profiler 里是谁在耗时**（8.6/8.7/8.9 是算子级），**再看代码写法**（8.1-8.5 是写法级）。
算子级替换收益最大、改动最小，应优先做。

---

### 8.1 mask 预计算：causal / padding mask 缓存复用

**严重度：🟡 P1 | 预估收益：随层数与 step 线性放大（27 层 × 50 步 = 1350 次重复构造）**

`causal mask`、`padding mask` 的形状只由 `seq_len` 决定，与 batch 内容无关。每层 attention
都重算一遍，等于把同一个常量矩阵构造上千次。

**问题代码**

```python
# 反例：每层 forward 都从 attention_mask 重新广播生成 additive_mask
attn_mask = (1 - attention_mask[:, None, None, :]) * -1e9   # 每层一次
```

**根因**

mask 构造是纯 Python + 逐元素算子，落在 vector 核上，本身单次只要几十微秒；
但 attention 层数多、去噪/生成循环步数多，乘起来就是可观的固定开销，
且每次都要新申请显存、写一遍、再读一遍，带宽也被白白消耗。

**修复方案**

```python
# 案例 1：causal mask 按长度缓存
_CACHE = {}
def get_causal_mask(L, device):
    if L not in _CACHE:
        m = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
        _CACHE[L] = m
    return _CACHE[L]

# 案例 2：padding / additive mask 整个 forward 只生成一次，往下传复用
# （反例见上；正例是把 attn_mask 提到 forward 入口构造一次，作为参数逐层传递）

# 案例 3：定长分档减少 cache miss
# 变长序列向上取整到 16 / 64 的倍数，命中率更高、缓存条目更少
L_pad = ((L + 15) // 16) * 16
mask = get_causal_mask(L_pad, device)
```

**注意**

- cache 的 key 必须包含 `(L, device, dtype)`；只按 `L` 缓存会在多卡/混合精度场景下串味。
- 缓存的是**常量 mask**。如果 mask 依赖 batch 内真实长度（如 padding），则只能"每 forward 构造一次"，不能跨 batch 缓存。
- 长序列场景优先用 `int8`/`bool` 存 mask 省带宽；变长可四舍五入到 16 的倍数以减少缓存条目。
- 缓存会让显存常驻，条目上限要收敛（分档 + LRU），否则长尾长度会把显存吃光。

---

### 8.2 预计算消除冗余同步（同步屏障消除）

**严重度：🔴 P0 | 实测收益：同步次数 6024→849，同步时间 172.6s→9.0s（某多视角视频生成模型 去噪循环）**

**原理**

PyTorch + torch_npu 的执行是**异步**的：CPU 把算子编码成 command 推进 NPU 的 stream 后立即返回。
一旦 CPU 需要读 NPU 上的数据（`.cpu()`、`.item()`、`torch.tensor(npu_tensor)`），框架必须调用
`aclrtSynchronizeStream` —— 阻塞等待流中**所有**排队操作完成，并刷新 NPU 的预取与调度缓冲。

代价不只是"等当前这个算子"：如果流里已经排了 30 层 × 50 步 = 1500 个操作，
一次同步就要等这 1500 个操作全部跑完，相当于每次同步都把 NPU 的"思考深度"清零。

**问题代码**

```python
# 反模式：去噪循环内每步都 D2H 取值 → 判断 → 再搬回
for step in range(50):                      # 50 步去噪
    for pair in seq_pairs:                  # 多组序列对
        npu_result = model(pair)

        cpu_result = npu_result.detach().cpu()      # 【同步屏障】排空整条流水线
        mask = cpu_result > 0.5
        neighbor_idx = torch.where(mask)[1]

        npu_idx = torch.tensor(neighbor_idx, device="npu")   # 【又一次同步】H2D
        pair = gather_from_indices(pair, npu_idx)
```

**修复方案**

```python
# 优化：索引预计算 + 延迟同步 + 循环不变量外提
cpu_neighbor_indices = build_neighbor_indices(seq_pairs)   # 初始化时算一次，常驻 CPU

for step in range(50):
    flat_pairs = seq_pairs.reshape(-1, *seq_pairs.shape[2:])   # reshape 外提，循环内不再做

    for pair_idx, pair in enumerate(flat_pairs):
        npu_pair = pair.to(device)
        npu_result = model(npu_pair)                    # 全程不触发同步

        if need_cpu_check(npu_result):                  # 只在真正需要时才同步
            cpu_result = npu_result.detach().cpu()

        neighbor_idx = cpu_neighbor_indices[pair_idx]   # 用预计算索引，不再 H2D
        npu_pair = scatter_update(npu_pair, neighbor_idx, cpu_result)
```

配套的还有一类"冗余 `.to()`"：`x.to(device)` / `x.to(dtype)` 在已经是目标设备/精度时是空操作，
但仍有函数调用与 Python 开销，循环内每次调用都在累积。改为**循环外一次性校验**即可：

```python
# 反模式
for step in range(50):
    x = x.to(device)          # 空操作但有调用开销
    x = x.to(torch.float16)   # 同上
    x = model(x)

# 正例
if x.device != device:      x = x.to(device)
if x.dtype != torch.float16: x = x.to(torch.float16)
for step in range(50):
    x = model(x)
```

**定位方法**

profiler 中检索 `aclrtSynchronizeStream` / `Host Synchronize` / `aten::to` 的 D2H 记录，
按"调用次数 × 单次等待"排序；同步点数量比单次耗时更能说明问题。

**注意**

- 优化前后必须做**数值等价性验证**：预计算索引的语义必须与运行时计算完全一致（尤其涉及 ignore 区、padding 区）。
- 不要为了"零同步"把 NPU 上的计算整体搬到 CPU，那会换来更大的损失（见案例 1.2）。
- 该模式适用于所有异步加速设备（NPU/TPU）；GPU 上同样存在，只是单次代价较小。

---

### 8.3 `torch.matmul` 替换为 `mul + sum` 组合

**严重度：🟡 P1 | 原文收益：提升 matmul 性能（未量化）**

**适用前提（必须满足）**：右矩阵**最后一维为 1**，即 `A[M,K] @ B[K,1]`。此时 cube 核要做 `M×K×1`
的 MMAD，利用率极低；改成 vector 核逐元素乘 + 沿 K 求和更快。

**问题代码（等价改写示例，同一文件 4 处 + 其他文件 1 处）**

```python
# 示意：bev→world 变换构建
bev_to_world = torch.matmul(
    self.bev_to_pose.view(1, 1, 4, 3).unsqueeze(1), bev_grid.unsqueeze(-1)
)  # ((1, 1, 1, 4, 3) @ (B x N, H, W, 3, 1) -> (B x N, H, W, 4, 1)
```

**修复方案**

```python
if IS_NPU_AVAILABLE:
    b_ = bev_grid.unsqueeze(-1)
    shape = b_.shape
    # 交换最后两维：[..., K, 1] -> [..., 1, K]，使其与左矩阵 [..., M, K] 广播对齐
    b = b_.reshape(shape[:-2] + (shape[-1], shape[-2]))
    bev_to_world = torch.mul(self.bev_to_pose.view(1, 1, 4, 3).unsqueeze(1), b).sum(-1).unsqueeze(-1)
else:
    bev_to_world = torch.matmul(
        self.bev_to_pose.view(1, 1, 4, 3).unsqueeze(1), bev_grid.unsqueeze(-1)
    )
```

同一文件其余 3 处形态一致（`4×4 @ [...,4,1]`、`3×3 @ [...,3,1]`），改法相同；
`models/necks/task_fusion/sequential_fusion.py` 与 `.../task_occ/view_transform.py` 各 1 处同理：

```python
# 通用模板
if IS_NPU_AVAILABLE:
    shape = b.shape
    b = b.reshape(shape[:-2] + (shape[-1], shape[-2]))     # [..., K, 1] -> [..., 1, K]
    out = torch.mul(a, b).sum(-1).unsqueeze(-1)            # [..., M, K] * [..., 1, K] -> sum(-1) -> [..., M, 1]
else:
    out = torch.matmul(a, b)
```

**根因**

- cube 核以 `16×16×16` 为基本计算块，最优基本块是 `128×128×128`；
  当 `N=1`、`K=4` 时，padding 后仍是 `16×16×16`，MAC 利用率只有个位数百分比。
- vector 核按元素并行，`mul + sum` 的访存完全连续，对这种"退化矩阵乘"反而更划算。

**注意**

- **不要无条件替换**。`K`、`N` 足够大（能填满 128×128×128 基本块）时，cube 仍然更快。
  Depth-Anything-3 的做法是**加阈值分支**：`m < 6` 才走 `mul + sum`，否则走 `einsum`：

  ```python
  def batch_matmul(A, b, equation="... i j, ... j -> ... i"):
      m = A.shape[-2]
      if m < 6:
          b_expended = b.unsqueeze(-2)
          return torch.mul(A, b_expended).sum(dim=-1)
      else:
          return einsum(A, b, equation)
  ```
- `reshape` 要求最后两维是连续内存；非连续张量先 `.contiguous()`，否则 reshape 会隐式拷贝，收益被吃掉。
- 用 `IS_NPU_AVAILABLE` 分支保留 GPU 路径，避免为了 NPU 牺牲 GPU 侧性能。

---

### 8.4 advanced indexing 替换为 mask 运算

**严重度：🔴 P0 | 原文收益：规避昇腾对 advanced indexing 支持不佳的问题（同类详见 3.4：94ms→0.2ms/call）**

`tensor[mask]` 这种布尔索引在昇腾上会落到 `aclnnIndex` / AI_CPU 路径：本质是随机访存，
只能标量式收集，无法向量化。改成"mask 转 float 后逐元素相乘再求和"，把随机访存变成连续访存。

**问题代码（`geo_scal_loss`，2 个文件同款）**

```python
# Remove ignore voxels
mask = ssc_target != ignore_label
nonempty_target = ssc_target != 0
nonempty_target = nonempty_target[mask].float()   # ← 布尔索引，AI_CPU 回退
nonempty_probs = nonempty_probs[mask]
empty_probs = empty_probs[mask]

intersection = (nonempty_target * nonempty_probs).sum()
precision = (intersection + bias) / (nonempty_probs.sum() + bias)
recall = (intersection + bias) / (nonempty_target.sum() + bias)
spec = (((1 - nonempty_target) * (empty_probs)).sum() + bias) / (
    (1 - nonempty_target).sum() + bias
)
```

**修复方案**

```python
bias = 0.001
# index优化：将 tensor[mask] 形式的布尔索引过滤，替换为 torch.sum(mask.float() * tensor) 的逐元素乘求和
if IS_NPU_AVAILABLE:
    valid_mask = (ssc_target != ignore_label)
    nonempty_target = (ssc_target != 0)
    valid_float = valid_mask.float()
    valid_nonempty_target = (nonempty_target & valid_mask).float()

    intersection = torch.sum(valid_nonempty_target * nonempty_probs)
    nonempty_probs_sum = torch.sum(valid_float * nonempty_probs)
    nonempty_target_sum = torch.sum(valid_nonempty_target)
    empty_target_sum = torch.sum((~nonempty_target & valid_mask).float())

    precision = (intersection + bias) / (nonempty_probs_sum + bias)
    recall = (intersection + bias) / (nonempty_target_sum + bias)
    spec = (torch.sum((~nonempty_target & valid_mask).float() * empty_probs) + bias) / (empty_target_sum + bias)
else:
    mask = ssc_target != ignore_label
    nonempty_target = ssc_target != 0
    nonempty_target = nonempty_target[mask].float()
    nonempty_probs = nonempty_probs[mask]
    empty_probs = empty_probs[mask]
    # …原逻辑不变
```

**改写要点（三步）**

1. 布尔索引 `x[mask]` → 元素乘 `mask.float() * x`（被过滤位置贡献 0，求和后自然消失）。
2. 计数 `x[mask].numel()` / `x[mask].sum()` → `mask.float().sum()` / `(mask.float() * x).sum()`。
3. 复合条件 `a[m & b]` → 先把条件合并成 `(m & b).float()`，再乘。

**注意**

- **只适用于"过滤后做归约"**（sum / mean / count）。如果过滤后还要 gather 成新张量、
  或后续依赖元素顺序，`mask` 方案无法等价，应走 3.4 的"展平 + `index_select`"路线。
- 语义等价性必须校验：`ignore_label` 参与运算的位置在两个分支中都应被完全屏蔽；
  `bias` 必须加在分子分母上（原文两个文件一处用 `0.001`、一处用 `0.00001`，迁移时不要抄错）。
- 不要盲目用 `masked_select` 替代：它内部仍是随机访存，只是换了个 API（见 perf_snippet 中 `tensor[mask] → masked_select` 的用法差异，二者适用场景不同）。
- 浮点累加顺序变化会带来末位差异，训练场景需确认在容差内（一般 `rtol=1e-5` 以内）。

---

### 8.5 Cast 优化：统一数据类型，减少 forward 内的精度往返

**严重度：🟡 P1 | 原文预期收益：3-5%**

**问题代码**

```python
# ===== 优化前 =====
# video_trainer.py
loss = (pred_seq.float() - target_seq.float()) ** 2
# BF16 → FP32，大量 Cast 操作
```

**根因**

模型在 BF16 下训练，但 loss 计算前把两个 BF16 张量都转成 FP32。每次 `.float()` 都是一次
全量读 + 写：不仅多两个算子，还要多申请两份同 shape 的 FP32 显存，带宽与显存双向浪费。
整网层面若各处 dtype 不统一（VAE FP32、主干 BF16、loss FP32），每个衔接点都会插一个 Cast。

**修复方案**

```python
# ===== 优化后 =====
# 1) 在 BF16 下计算 loss，只在最后转 FP32
loss = ((pred_seq - target_seq) ** 2)          # 全程 BF16
loss = loss.float()                                     # 仅在最终标量处转一次

# 2) 或者直接用 NPU 优化的 MSE（内部做了 dtype 处理）
import torch_npu
loss = torch_npu.npu.mse_loss(pred_seq, target_seq)

# 3) 全局配置：整网统一 BF16，避免 forward 中频繁转换
model_config = {
    'dtype': torch.bfloat16,
    'vae_dtype': torch.bfloat16,   # VAE 也用 BF16
}
# 让数据在整个 forward 过程中保持 BF16
```

**注意**

- **精度优先**：loss / 归约类计算在 BF16 下累积误差明显（每步上千个元素的平方和）。
  稳妥做法是"BF16 算逐元素，FP32 算归约"：`((a - b) ** 2).float().mean()`；
  若直接 BF16 归约，必须做精度回归。
- 并非所有算子支持 BF16：例如 `aclnnReplicationPad3d` 不支持 BF16，需临时升 FP32 再降回
  （某多视角视频生成模型 的 `pad_for_3d_conv` 即此写法）。这类"必要的 Cast"不要误删。
- 与 AMP `autocast` 混用时，注意 autocast 会按算子白名单自动插 Cast，手工 `.float()` 可能与之重复。
- 收益随 Cast 数量增长：单点收益小，全局统一 dtype 后收益才明显（原文 3-5% 是整网口径）。

---

### 8.6 batchmatmul 优化：cube 利用率过低时改用 vector 计算

**严重度：🟡 P1 | 原文实测：`BatchMatMulV2` 占计算时间 10.9%、单算子最大 27ms；优化后整网单步 -430ms**

**定位过程（可复用）**

1. `op_statistic.csv` 按总耗时排序，发现 `BatchMatMulV2` 排第 2：

   | OP Type | Core Type | Count | Total Time | Avg Time(us) | Max Time(us) | Ratio(%) |
   |---------|-----------|-------|-----------|--------------|--------------|----------|
   | NonMaxSuppressionV3 | AI_CPU | 42 | 1433460 | 34130 | 84650 | 31.4 |
   | BatchMatMulV2 | AI_CORE | 115 | 535150 | 4653.4 | 27350 | 10.9 |

2. 到 `kernel_details.csv` 查这条最大耗时算子的真实 shape：
   输入 `"2,7,1,1,4,4;2,1,2035,13,1,4"`，`aic_mac_ratio = 0.02` —— **MAC 利用率只有 2%**。
3. 结论：左矩阵 `[4,4]`、右矩阵 `[1,4]`（转置后 `[4,1]`），做的是退化矩阵乘，cube 核根本喂不饱。

**原理**

matmul 是 `C[i,j] = Σ_p A[i,p]·B[p,j]`。cube 核按 `16×16×16`（不足则 padding）分块，
最优基本块 `128×128×128`。当 `M=4, K=4, N=1` 时，padding 到 `16×16×16` 仍只有 2% 有效计算。

改写成 vector 运算，可以逐层消掉 for 循环：

```python
# 原始：三层 for，每次 1 次乘加，复杂度 2mnk
for i in range(m):
    for j in range(n):
        for p in range(k):
            C[i, j] += A[i, p] * B[p, j]

# 第 1 步：内层 p 变成向量点积，复杂度降到 mn
for i in range(m):
    for j in range(n):
        C[i, j] = (A[i, :] * B[:, j]).sum()

# 第 2 步：mul + reducesum + 广播，再消掉 j（N 方向）
for i in range(m):
    C[i] = (A[i, :].unsqueeze(-1) * B).sum(0)

# 第 3 步：再消掉 i（M 方向），一次性完成
C = (A.unsqueeze(-1) * B.unsqueeze(0)).sum(1)
```

**训练代码写法（多维 batch）**

```python
# 原始
points_2d = torch.matmul(
    lidar2img_mat[:, :, None, None], pts_expanded[:, None, ..., None]
).squeeze(-1)

# 优化：左 [2,7,1,1,4,4] → 广播到 [2,7,2035,13,4,4] 后升维 [...,4,4,1]
#       右 [2,1,2035,13,1,4] → 广播到 [2,7,2035,13,1,4] 后升维 [...,1,4,1]
#       逐元素 mul 后沿倒数第 2 维（K 轴）求和
points_2d = (
    (lidar2img_mat[:, :, None, None].unsqueeze(-1))
    * (pts_expanded[:, None, ..., None].unsqueeze(-3))
).sum(-2).squeeze(-1)
```

广播后的中间张量 shape 为 `[2,7,2035,13,4,4]`（约 23.7 MB，FP32），仍可控。

**使用限制（原文明确给出）**

> 适用于 matmul 左右矩阵维度比较大，并且**实际做 matmul 的 shape 比较小**、不能完全利用 cube 利用率时。

**注意**

- 判断门槛看 `aic_mac_ratio`（MAC 利用率）：低于 ~10% 才考虑换 vector；正常 shape 下 cube 仍全面占优。
- 广播会放大中间显存：`[B,D1,D2,D3,M,K]` 是原右矩阵的 `M` 倍。batch 大时先算显存，再决定是否分块。
- `.sum(-2)` 的轴必须与 K 轴一致；写错轴不会报错，只会静默算出错结果 —— 必须用 `torch.allclose` 对比原 matmul。
- 求和顺序变化会导致末位差异（FP32 一般 1e-6 内），训练场景需回归。

---

### 8.7 解三角矩阵专用算子替换（直接替换，性能默认提升）

**严重度：🔴 P0 | 原文实测：1.05ms→0.7ms（33%）、70ms→16ms（77%）**

**做法就是一步替换**：新算子由算子团队开发并已随镜像/算子包发布，调用方只改函数名，不改算法。

```python
# 原始写法（通用路径）：落到 aten::linalg_solve_triangular
x = torch.linalg.solve_triangular(A, B, upper=True, left=True, unitriangular=False)

# 昇腾写法：直接替换为专用算子（参数语义与 torch 一致）
from ad_driving import solve_triangular
x = solve_triangular(A, B, upper=True, left=True, unitriangular=False)
```

**为什么值得替换**

profiling 中 `MatrixTriangularSolve` 走的是 **AI_CPU**，单次 27ms 级别，与 vector/cube 核的算子完全不在一个量级：

| Type | Accelerator Core | Count | Total Time(us) | Avg Time(us) | Max Time(us) | Min Time(us) |
|------|------------------|-------|----------------|--------------|--------------|--------------|
| MatrixTriangularSolve | **AI_CPU** | 6 | 164126.4 | 27354.4 | 27908.1 | 26893.8 |

原因很直接：解三角是**逐行依赖的回代**，第 i 行必须等第 i-1 行算完，天然串行；
AI_CPU 只能单线程顺序推进。专用 AscendC 算子的做法是：

- 按 batch 维切到多核（`batchPerCore` + `batchRemainder` 均衡），把"串行的行依赖"并行到 batch 上；
- 每行 `CopyIn → Compute → CopyOut` 用 ping-pong 双缓冲，让搬运与计算重叠；
- 批量搬运（`DataCopyPad` 一次搬多个 batch），消除 `GetValue/SetValue` 这类逐点访问。

**性能对比（原文）**

| shape | AI 生成代码 | 优化后代码 | 性能提升 |
|-------|------------|-----------|---------|
| (4, 200, 200, 2, 1) | 1.05ms | 0.7ms | 33% |
| (10, 10, 10, 256, 128) | 70ms | 16ms | 77% |

**适用与限制**

- 支持 dtype：`float32` / `float16`（`TILING_KEY` 0/1）；BF16 需确认算子包版本。
- `left=False`（`X·A = B`）在 host 侧通过转置复用左除：`X·A = B ⇒ Aᵀ·Xᵀ = Bᵀ`，
  求解后再转置回来，并把 `upper` 取反。**这会多两次 `transpose+contiguous`**，能改成左除就改。
- 不支持 batch 广播（`A` 与 `B` 的 batch 维必须已对齐）；fp16 路径无 FP32 累加，长矩阵精度需回归。
- 一维 `B` 的布局在部分实现对不齐，优先传二维 `[..., N, K]`。

**验证方式**

用等价性单测覆盖 `upper/lower × left/right × unitriangular × batch × fp16`，fp16 容差取
`rtol=0.02, atol=0.01`（仓库 `ops/tests/torch/test_solve_triangular.py` 即此口径）；
再做一次整网 loss 曲线对齐，确认无精度漂移。

**附：自研 AscendC 算子的三条硬约束（供需要自研时参考）**

| 约束 | 说明 | 替代方案 |
|------|------|---------|
| 禁用 `GlobalTensor::GetValue()` | 逐点读 GM，循环调用会带来数量级性能损失 | `DataCopyPad` 批量搬入 UB 后再取值 |
| 禁用 `GlobalTensor::SetValue()` | 同上 | `DataCopyPad` |
| 禁用 `DataCopy(GM↔UB)` 处理非对齐 | 无法处理尾块 | `DataCopyPad` + `leftPadding/rightPadding` |

另：tiling 的"单次循环任务数"必须按 UB 实际可用空间反算（`availableUB / perBatchBytes`），
不能写死 `MAX_PARALLEL_BATCH` —— 写小了浪费 UB，写大了大 shape 直接爆 UB。

---

### 8.8 SyncBatchNorm 分布式统计量算子替换（world_size 越大收益越明显）

**严重度：🟡 P1（`world_size ≥ 16` 且 BN 密集的模型按 🔴 P0 处理） | 收益口径：理论估算，未整网实测**

`nn.SyncBatchNorm` 每一步都要跨 rank 同步 mean / var。原生实现是三段式：
「本地统计 → `all_gather` 收集 → CPU 侧重算全局统计」。昇腾侧有对应的三个 NPU
原生算子，可以改成「本地规约 → 一次连续 gather → 设备侧更新全局统计」，
数学上完全等价，调用方只改实现、不改模型结构。

**落地方式：在线猴子补丁（不改模型代码）**

参考代码：`templates/sync_batchnorm_patch.py`。整个替换在运行时完成，分三步：

| 步骤 | 函数 | 做的事 |
|---|---|---|
| ① 读取原实现 | `capture_original()` | `inspect.getsource()` 抓 `SyncBatchNorm.forward` **和** `torch.nn.modules._functions.SyncBatchNorm`（真正的旧算子写在后者里），把行数、命中的旧算子落日志 |
| ② 自己实现一版 | `build_patched_forward()` | 照搬原实现的判定逻辑（动量、`num_batches_tracked`、是否需要同步），只把「同步统计量」那一段换成 `torch_npu` 三个算子 |
| ③ 替换 | `apply()` | `SyncBatchNorm.forward = 新实现` |

替换的是**类方法**，所以 `nn.SyncBatchNorm` 和 `convert_sync_batchnorm()` 转出来的所有层
一起生效，不用逐层改。训练脚本里建完模型之后调一次即可：

```python
from sync_batchnorm_patch import apply, revert, capture_original

info = capture_original()      # 可选：把原实现指纹落日志留痕
print(info.deprecated_ops)     # 命中说明确实在走慢路径，如 ['batch_norm_stats', 'all_gather(', ...]

ok = apply()                   # 返回 False 表示未替换（无 torch_npu / 算子版本过低），训练照常
...
revert()                       # 需要回滚时
```

安全边界都在代码里：没有 `torch_npu` 或算子包里缺 `batch_norm_reduce` /
`batch_norm_gather_stats_update` 时不替换、只打 warning；推理态、`world_size == 1`、
未初始化进程组时自动走原生 `F.batch_norm` 分支；重复 `apply()` 幂等。

**第 ① 步读到的原实现（PyTorch）**

```python
mean, invstd = torch.batch_norm_stats(input, eps)                     # ① 本地统计量
combined_list = [torch.empty_like(combined) for _ in range(world_size)]
dist.all_gather(combined_list, combined, process_group, async_op=False)  # ② world_size 次收集
combined = torch.stack(combined_list, dim=0)                          # ③ 再一次全量拷贝
mean, invstd = torch.batch_norm_gather_stats_with_counts(...)         # ④ 算全局统计量
```

**第 ② 步自己实现的一版（`torch_npu`）**

```python
from torch_npu import batch_norm_reduce, batch_norm_gather_stats_update

input_tensor = input_tensor.contiguous()
input_shape = input_tensor.shape
# 重塑成 (N, C, 1, H*W)，匹配 NPU 算子的最优输入格式
input_tensor_ = input_tensor.reshape(input_shape[0], input_shape[1], 1, -1)

# ① 本地 sum / sum_square，纯设备侧规约
sum_val, sum_square_val = batch_norm_reduce(input_tensor_, eps)
count = torch.full((1,), input_tensor.numel() // input_tensor.size(1),
                   dtype=sum_val.dtype, device=sum_val.device)
combined = torch.cat([sum_val, sum_square_val, count], dim=0)          # (2C + 1)

# ② 一次预分配 + 一次连续 gather，省掉 stack
combined_list = torch.empty((world_size,) + combined.shape,
                            dtype=combined.dtype, device=combined.device)
dist.all_gather_into_tensor(combined_list, combined, process_group, async_op=False)

sum_all, square_sum_all, count_all = torch.split(combined_list, input_shape[1], dim=1)

# ③ 全局 mean/invstd 在设备侧算，running_mean/var 原地更新
mean, invstd = batch_norm_gather_stats_update(
    input_tensor, sum_all, square_sum_all, running_mean, running_var,
    momentum, eps, count_all.view(-1))

out = torch.batch_norm_elemt(input_tensor, weight, bias, mean, invstd, eps)
```

反向同理：本地 `batch_norm_backward_reduce` 算 `sum_dy / sum_dy_xmu` → 一次
`all_reduce` 合并 → `batch_norm_backward_elemt` 出输入梯度，
`grad_weight / grad_bias` 直接取自 reduce 的返回值。

**与原生实现的差异**

| 方面 | 原生 | 昇腾 | 作用 |
|---|---|---|---|
| 本地统计 | `torch.batch_norm_stats` | `torch_npu.batch_norm_reduce` | 纯设备侧规约，避免统计量回 CPU |
| 收集 | `all_gather` + `stack` | `all_gather_into_tensor` | 1 次分配替代 `world_size` 次；省掉 `stack` 的全量拷贝 |
| 全局统计 | `batch_norm_gather_stats_with_counts` | `torch_npu.batch_norm_gather_stats_update` | 设备侧计算，顺带原地更新 running 统计 |
| 内存 | `world_size` 个小 tensor | 1 块连续内存 | 减少碎片与分配次数，连续访问更友好 |
| 布局 | 保持原始 shape | reshape 成 `(N, C, 1, H*W)` | 匹配 NPU 算子输入格式 |

**收益口径（重要）**

原文给的是**理论估算**：输入 `(4, 256, 64, 64)`、`world_size = 160` 时，
原生约 9ms（stats 1ms + gather 5ms + stack 2ms + 计算 1ms），
昇腾约 2.6ms（reduce 0.3ms + gather 2ms + update 0.3ms），约 **3.5x**。

这个数字**未做整网复测，不能直接引用为结论**，落地必须按 step 11~200 均值重新测。
收益随 `world_size` 与通道数 `C` 放大；`world_size ≤ 8` 时通常观察不到明显差异
（通信量小、`stack` 开销也小）。

**适用与限制**

- 仅训练态使用；推理走普通 `BatchNorm` 即可，不需要分布式统计。
- 依赖 `torch_npu`，且必须已初始化 `process_group` 与世界大小。
- 需要额外一块 `world_size × (2C + 1)` 的连续显存，`C` 大 / `world_size` 大时先算显存。
- `running_mean / running_var` 由 `batch_norm_gather_stats_update` 原地更新，
  替换后不要再手动更新一次，否则动量会被计两遍。

**排查方式**

```bash
grep -rn "SyncBatchNorm\|sync_batch_norm\|batch_norm_stats\|batch_norm_gather_stats" <code_path> --include="*.py"
```

命中原生 `SyncBatchNorm`，且 profiler 里 `all_gather` / `Stack` 出现在 BN 的步频上，
就按本节替换。

**验证方式**

落地前先跑参考代码自带的自检（不需要 NPU，CPU 就能跑）：

```bash
python templates/sync_batchnorm_patch.py --self-test
```

它会用 CPU 侧的等价算子桩跑一遍补丁，校验：补丁后前向数值与原生 `F.batch_norm`
逐元素一致（实测 max|Δ|≈9.5e-07）、`running_mean/running_var` 更新一致、
`grad_weight/grad_bias` 一致，以及反向调用链是
「一次 reduce → 一次 all_reduce → 一次 elemt（count 用全局样本数）」。
**注意**：`grad_input` 的数值在 CPU 上无法当标尺（原生 `batch_norm_elemt` /
`batch_norm_backward_*` 只在 NPU/CUDA 后端有 kernel，桩与 aten 在 eps 项上处理不同），
所以自检只校验它的调用链与有限性；`grad_input` 的数值对齐要在 NPU 上做。

上机后的验证：

- 数值：同 seed、同数据下对比 `running_mean / running_var` 与 loss 曲线，
  BF16 用 `rtol=1e-2, atol=1e-2`，FP32 用 `rtol=1e-5, atol=1e-6`；
- 性能：profiler 中 BN 段 `all_gather` 次数与耗时下降，且没有新增 D2H 同步；
- 回归：至少跑完一个完整 epoch，确认统计量没有跑偏（BN 类问题通常第 2 个 epoch 才暴露）。

**常与之配套的优化**：融合优化器（如 `NpuFusedAdamW`，减少优化器段通信）、
梯度检查点（省显存）、AMP 混合精度（减计算与显存）、绑核（把计算固定到指定核）。

---

### 8.9 attention 排布直通：`nn.MultiheadAttention` 的 BNSD 路径 → `torch_npu.npu_fusion_attention` 原生排布

**严重度：🟡 P1（attention 层数多、序列长、attention 段占比高的模型按 🔴 P0 处理） | 收益口径：预期值（attention 段融合为单算子 + 进出转置全消），未整网实测，落地须按 step 11~200 均值复测**

**原理**

`torch_npu.npu_fusion_attention`（昇腾 FlashAttention 融合算子）原生支持多种 QKV 排布，`input_layout` 一次指定、输出布局随输入：

| input_layout | Q/K/V 形状 | 输出形状 | 匹配的数据流写法 |
|---|---|---|---|
| `BSH` | `[B, S, N·D]` | `[B, S, N·D]` | `batch_first=True` 的 `nn.MultiheadAttention` / HF transformers |
| `SBH` | `[S, B, N·D]` | `[S, B, N·D]` | `batch_first=False`（默认）的 `nn.MultiheadAttention`、seq-first 主干 |
| `BSND` | `[B, S, N, D]` | `[B, S, N, D]` | 手写 attention 常见的 4D 排布 |
| `BNSD` | `[B, N, S, D]` | `[B, N, S, D]` | 逐头视角 / 部分 KV Cache 实现 |

**原生支持多排布的含义有二**：

1. **不需要把 Q/K/V 摆成 `[B, N, S, D]`（BNSD）一种格式才能算**。选一个与上下游数据流一致的排布，进出 attention 的 reshape/transpose 就可以全部消失
2. **`matmul + 加 mask + softmax + matmul` 多算子链融合为单算子**：softmax 分数矩阵 `[B, N, S, S]` 不再材料化到显存，HBM 读写次数大减，长序列下显存峰值同步大幅下降

不同排布适配不同注意力算子，**合理切换 QKV 维度布局，是昇腾侧注意力性能调优的重要方向**。

**问题代码**

普通 `nn.modules.MultiheadAttention` 与仿其写法的手写 attention 都在 BNSD 路径上工作。QKV 送入注意力机制参与计算前原始维度排布为 `[S, B, H]`（`nn.Linear` 对 `[S, B, H]` 投影天然保持该排布），代码执行多次维度重塑与转置操作、完成多轮 shape 变换，将 QKV 的数据排布从 `[S, B, H]` 转换为 `[B, N, S, D]`（BNSD）再参与计算，输出侧再转回：

```python
# 反模式：QKV 原始排布 [S, B, H]，为满足 BNSD 计算路径多轮转置
q, k, v = self.qkv(x).chunk(3, dim=-1)              # 各 [S, B, H]
S, B, H = q.shape
N, D = self.num_heads, H // self.num_heads

q = q.reshape(S, B * N, D).transpose(0, 1)          # [S, B·N, D] → [B·N, S, D]
k = k.reshape(S, B * N, D).transpose(0, 1)
v = v.reshape(S, B * N, D).transpose(0, 1)
q, k, v = (t.reshape(B, N, S, D) for t in (q, k, v))  # → BNSD；进 matmul 时物化/插 TransData

attn = torch.matmul(q, k.transpose(-2, -1)) * (D ** -0.5)   # [B, N, S, S] 全量材料化
attn = attn.masked_fill(~mask, float("-inf"))
attn = torch.softmax(attn, dim=-1)
out = torch.matmul(attn, v)                          # [B, N, S, D]
out = out.transpose(2, 0, 1, 3).reshape(S, B, H)     # 输出侧又物化转回 [S, B, H]
```

直接使用 `nn.MultiheadAttention` 同理——其内部 `F.multi_head_attention_forward` 就是把 `[S, B, E]` reshape/transpose 成 `[B·N, S, D]` 走两次 BatchMatMul、输出再转回，且默认 `need_weights=True` 还会额外材料化注意力权重并逐头求平均：

```python
self.attn = nn.MultiheadAttention(H, N)
out, _ = self.attn(x, x, x, attn_mask=mask)   # x: [S, B, E]，内部同走 BNSD 路径
```

**根因**

- **转置物化**：q/k/v 进 + out 出共 4 次大张量布局变换，每次物化都是全量 HBM 读写，按层数 × 步数放大
- **非融合计算**：两次 BatchMatMul + mask + softmax 逐算子执行，`[B, N, S, S]` 分数矩阵全程驻留显存，长序列下 S² 项的显存与带宽开销是 attention 段的主要成本

**修复方案**

移除 QKV 从 `[S, B, H]` 到 `[B, N, S, D]` 的形状变换代码，直接用 `[S, B, H]`（SBH）格式的 QKV 进行注意力机制的计算：

```python
import torch_npu

q, k, v = self.qkv(x).chunk(3, dim=-1)              # [S, B, H] 保持原排布，零转置
scale = 1.0 / math.sqrt(D)

# input_layout="SBH"：Q/K/V 与输出都是 [S, B, N·D]，与 [S, B, H] 天然一致
out = torch_npu.npu_fusion_attention(
    q, k, v,
    head_num=N,
    input_layout="SBH",
    scale=scale,
    attn_mask=mask,          # bool 掩码（广播到 [B, N, Sq, Skv]），True=参与计算，与 PyTorch 语义一致
    keep_prob=1.0,           # dropout 保留概率，训练带 dropout 时 < 1.0
)[0]                         # 返回 tuple，[0] 为 attention 输出
# out 即 [S, B, H]，直接进入后续输出投影——进出 attention 的转置全部消失
```

排布选择跟着**上下游数据流**走，不跟着算子示例走：batch-first（`[B, S, H]`）数据流选 `BSH`；已持有 4D 张量选 `BSND` / `BNSD`。`nn.MultiheadAttention` 无法只换排布（内部布局写死），需把该层改写为"QKV 投影 + `npu_fusion_attention` + 输出投影"的等价结构（权重直接搬 `in_proj_weight` / `out_proj.weight`）。

**mask 与高级特性**

- `attn_mask`：bool 张量；纯因果场景可用 `sparse_mode="causal"` 代替传 mask，省一次大张量构造与读取
- `pse`：相对位置偏置（ALiBi 类），替代手工加 bias
- `padding_mask`：`[B, S_kv]` 有效长度掩码
- `actual_seq_qlen` / `actual_seq_kvlen`：变长 packed 序列段边界

---

## 九、优化器低效配置与融合优化

### 9.0 三个方法速查

| # | 方法 | 触发信号 | 改写方向 | 改动量 |
|---|------|---------|---------|--------|
| 9.1 | param_group 按 lr 合并 | 构造优化器时每参数一个 dict，`len(optimizer.param_groups)` ≈ 参数总数 | 同 lr 参数并入同一 group，算子下发从 N 组降到 K 组 | 中（改 `Optimizer.__init__`） |
| 9.2 | torch AdamW `fused=True` | 用 `torch.optim.AdamW` 且未开融合 | 配置加一行 `fused=True` | **低（一行配置）** |
| 9.3 | `NpuFusedAdamW` + 融合梯度裁剪 | NPU 上追求优化器融合上限 | 换 `torch_npu.optim.NpuFusedAdamW` + 自定义 OptimWrapper 走 `clip_grad_norm_fused_` | 中 |

---

### 案例 9.1：优化器参数合并分组 — N 个单参数 param_group 使 foreach 批量失效

> **严重度：🟡 P1 重要** | **预估收益：视参数数量（数百参数模型的优化器段算子下发次数从 N 组降至 K 组；理论分析值）**

**问题代码**：
```python
# 反模式：每个参数单独一个dict
params = [
    {'params': [param_0], 'lr': 0.01, 'weight_decay': 0.0001},
    {'params': [param_1], 'lr': 0.01, 'weight_decay': 0.0001},
    {'params': [param_2], 'lr': 0.001, 'weight_decay': 0.0001},
    {'params': [param_3], 'lr': 0.001, 'weight_decay': 0.0001},
    # ... 共 N 个参数，每个参数一个独立的 param_group
]
optimizer = torch.optim.SGD(params, lr=0.01)
```

PyTorch `Optimizer.__init__` 原始实现直接把这些 dict 当作 param_groups 处理：

```python
# optimizer_before.py: __init__ 中的原始逻辑
param_groups = list(params)          # 直接将输入作为 param_groups
if not isinstance(param_groups[0], dict):
    param_groups = [{"params": param_groups}]
for param_group in param_groups:
    self.add_param_group(cast(dict, param_group))
```

结果：N 个参数产生 N 个 param_group，每个 group 仅含 1 个参数。

**根因**：
- 优化器的 foreach 路径（`torch._foreach_*` 批量算子）以 **param_group 为批量单位**：一轮 foreach 算子处理一个 group 内的全部参数；group 间超参数不同，无法跨 group 合并
- N 个单参数 group → foreach 每轮只处理 1 个 tensor，批量机制完全失效，退化为 N 轮小算子链下发（AdamW 每轮约 10 个 foreach 算子，N=500 参数 → 每步约 5000 次小算子下发）

**优化思路**：将具有相同学习率（lr）及其他超参数的参数合并到同一个 param_group。foreach 算子可以对一个 param_group 内的所有参数进行批量处理，合并后算子下发次数从"参数总数"降低为"不同 LR 值的数量"。

**修复方案**：在 `Optimizer.__init__` 中新增 LR 分组逻辑，在参数传入 `add_param_group` 之前，先按 lr 值进行聚合：

```python
# optimizer.py: __init__ 中新增的LR分组逻辑

# 学习率分组
new_params = {
    'other': {"params": []},   # 未显式指定 lr 的参数归入默认组
}

for param in params:
    if 'lr' not in param.keys():
        new_params['other']['params'].append(param['params'][0])
        continue
    if param['lr'] not in new_params.keys():
        # 以首个同 lr 的 dict 为组模板（保留其全部超参数）
        # 注意不能直接 new_params[param['lr']] = param：
        # 下方 append 会把模板自带的参数再追加一次 → 首个参数每步被更新两次
        group = dict(param)
        group['params'] = []
        new_params[param['lr']] = group
    assert param['weight_decay'] == new_params[param['lr']]['weight_decay']
    if 'lr_mult' in param.keys():
        assert param['lr_mult'] == new_params[param['lr']]['lr_mult']
    new_params[param['lr']]['params'].append(param['params'][0])

params = list(new_params.values())
```

**注意事项**：
- 合并的前提是同 lr 组内 `weight_decay`（及 `lr_mult`，若使用）完全一致——assert 直接报错拦截；静默合并不同超参数才是真正的正确性问题
- `lr_mult` 不是 torch.optim 标准键（fairseq/mmf 约定）：模板组未携带而后续 dict 携带时，assert 取值会 KeyError，按需适配

---

### 案例 9.2：torch.optim.AdamW 未启用融合模式（fused=True）

> **严重度：🟡 P1 重要** | **预估收益：优化器段耗时下降（一行配置、零代码改动；理论分析值）**

**问题代码**（mmengine 配置）：
```python
# config.py — 反模式：默认逐算子链的 AdamW
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
        # fused=True 缺失
    ),
    clip_grad=dict(max_norm=35, norm_type=2),
)
```

**根因**：
- 标准 AdamW 每参数一串 pointwise 算子：一/二阶动量更新、bias correction、weight decay、参数更新——foreach 批量下每 group 仍是约 10 个 foreach 算子下发 + 多次中间张量读写
- `fused=True` 将整条更新链融合为单次融合 kernel 调用，算子下发次数与中间显存读写同时下降

**修复方案**：
```python
# config.py
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
        fused=True,  # 启用融合模式
    ),
    clip_grad=dict(max_norm=35, norm_type=2),
)
```

---

### 案例 9.3：`torch_npu.optim.NpuFusedAdamW` + 融合梯度裁剪

> **严重度：🟡 P1 重要** | **预估收益：优化器段 + 梯度裁剪段合计耗时下降（NPU 专用融合路径，上限高于 9.2；理论分析值）**

`torch_npu.optim.NpuFusedAdamW` 是 torch_npu 提供的 NPU 融合优化器（`NpuFusedOptimizerBase` 家族），
融合程度比 torch 的 `fused=True` 更深，并提供配套的融合梯度裁剪 `clip_grad_norm_fused_()`。

**Mmengine 配置文件**：
```python
# config.py
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='NpuFusedAdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
    ),
    clip_grad=dict(max_norm=35, norm_type=2),
)
```

**在 mmengine 中注册优化器**（mmengine < 0.7.3 必须；v0.7.3 起默认支持 NPU 融合优化器，可以不用注册）：
```python
# 在训练代码或自定义模块中
from torch_npu.optim import NpuFusedAdamW
from mmengine.registry import OPTIMIZERS

OPTIMIZERS.register_module(name='NpuFusedAdamW', module=NpuFusedAdamW)
```

**NpuFusedAdamW 梯度裁剪函数修改**：

使用 NpuFusedAdamW 时，必须将 mmengine 默认的梯度裁剪替换为融合版本，重写 OptimWrapper 的
`clip_grads` 方法：

```python
from mmengine.optim import OptimWrapper
from torch_npu.optim.npu_fused_optim_base import NpuFusedOptimizerBase


class NpuFusedOptimWrapper(OptimWrapper):
    """使用融合梯度裁剪的 OptimWrapper，适配 NpuFusedOptimizer。"""

    def clip_grads(self, params):
        if isinstance(self.optimizer, NpuFusedOptimizerBase):
            # 使用 NPU 融合梯度裁剪
            return self.optimizer.clip_grad_norm_fused_(
                max_norm=self.clip_grad_kwargs.get('max_norm', 1.0),
                norm_type=self.clip_grad_kwargs.get('norm_type', 2),
            )
        else:
            # 回退到标准梯度裁剪
            return super().clip_grads(params)
```

注册并使用自定义 Wrapper：
```python
from mmengine.registry import OPTIM_WRAPPERS
OPTIM_WRAPPERS.register_module(name='NpuFusedOptimWrapper', module=NpuFusedOptimWrapper)
```

更新后的配置文件：
```python
# config.py
optim_wrapper = dict(
    type='NpuFusedOptimWrapper',  # 使用自定义 Wrapper
    optimizer=dict(
        type='NpuFusedAdamW',
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=1e-2,
    ),
    clip_grad=dict(max_norm=35, norm_type=2),
)
```

**为什么需要修改梯度裁剪**：标准 `clip_grad_norm_()` 逐参数遍历梯度，会破坏融合张量的结构；
`clip_grad_norm_fused_()` 直接在合并后的梯度张量上操作，才能保持性能收益。只换优化器不改裁剪，
逐参数裁剪的开销与融合收益互相抵消。

**注意事项**：
- 融合优化器把同 group 的参数/梯度/优化器状态合并成连续大张量，分组越少融合越充分——与 9.1 的 param_group 合并正交叠加
- `clip_grad_norm_fused_` 的 `max_norm`/`norm_type` 从 `clip_grad` 配置透传，语义与原 `clip_grad_norm_` 一致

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

### P0/P1：GPU→NPU 迁移改写（第八章）

- [ ] causal / padding mask 是否每层、每次 forward 重建？（应按 `seq_len` 缓存，见 8.1）
- [ ] profiler 中 `aclrtSynchronizeStream` / Host Synchronize 次数是否异常多？（预计算 + 延迟同步，见 8.2）
- [ ] 循环内是否有冗余 `.to(device)` / `.to(dtype)`？（循环外一次性校验，见 8.2）
- [ ] 是否有右矩阵末维为 1 的 `torch.matmul`？（改 `mul + sum`，见 8.3）
- [ ] 是否有 `tensor[mask]` 布尔索引后做 sum/mean/count？（改 mask 乘求和，见 8.4）
- [ ] forward 内是否有 `.float()` ↔ `.bfloat16()` 往返？（统一 dtype，见 8.5）
- [ ] profiler 中 `BatchMatMulV2` 占比是否偏高且 `aic_mac_ratio` < 10%？（改 vector mul+reducesum，见 8.6）
- [ ] 是否有 `torch.linalg.solve_triangular` / `MatrixTriangularSolve` 落在 AI_CPU？（直接替换专用算子，见 8.7）
- [ ] attention 是否走 `nn.MultiheadAttention` / 手写 matmul+softmax 的 BNSD 路径，QKV 前后多轮 reshape/transpose？（应换 `torch_npu.npu_fusion_attention`，`input_layout` 选与上下游一致的排布，见 8.9）

### P1：优化器配置与融合（第九章）

- [ ] 构造优化器时是否每个参数一个独立 dict？（`len(optimizer.param_groups)` ≈ 参数总数；应按 lr 合并分组，见 9.1）
- [ ] `torch.optim.AdamW` 是否未启用 `fused=True`？（一行配置即可，见 9.2）
- [ ] 使用 `NpuFusedAdamW` 等融合优化器时，梯度裁剪是否仍走标准 `clip_grad_norm_`？（必须改用 `clip_grad_norm_fused_`，否则收益被抵消，见 9.3）
- [ ] 旧版 mmengine（< 0.7.3）下使用 `type='NpuFusedAdamW'` 是否缺少 `OPTIMIZERS` 注册？（v0.7.3 起内置；自定义 OptimWrapper 任何版本都需注册，见 9.3）

### P1：算子效率

- [ ] 是否有 `torch.inverse` 等 NPU 上低效的算子？
- [ ] 是否有 `reshape`+`permute`+`flatten` 隐式拷贝链？
- [ ] 是否有 `np.where` 全量扫描可以用 `defaultdict` 替代？
- [ ] 是否有多维高级索引 `x[idx_a, idx_b]` / 多维散射赋值？（应展平为 1D `index_select` / `index_copy_`，见 3.4）
- [ ] profiling 中是否出现 `aclnnIndex` 或 AI_CPU 回退？（算子映射速查见 3.5）
- [ ] 含 LoRA/PEFT 的推理是否未 merge 权重？（应融合后部署，见 3.6）
- [ ] 二元运算（`*`、`+` 等）是否带隐式广播且小操作数被复制放大？（应显式 `expand` 消除物理拷贝，见 3.9）
- [ ] `amax`/`amin`/`sum`/`mean` 的 dim 是否非末尾维度？（应 permute 到末尾避免反向 ReduceSum 标量慢路径，见 3.11）

### P1：CPU 端算法

- [ ] 是否有 O(N×G) 全量扫描可以用 O(N) 替代？
- [ ] 是否有静态文件重复读取无缓存？
- [ ] 是否有 `shapely.contains(Point(x,y))` 逐点循环？
- [ ] 是否有函数内部重复 `import`？
- [ ] 是否有 Python `while` 循环可以用 numpy 向量化替代？
- [ ] 是否有 `try/except FileNotFoundError` 可以用 `is_file()` 预检替代？
- [ ] 是否有 `np.vectorize` 逐元素调用 Python 函数？（应改预填充 + 掩码 + Fancy Indexing 查表，见 4.6）
- [ ] 是否有多键 `np.lexsort` 做多维坐标排序？（应线性化为一维索引后单趟 `argsort`，见 4.7）
- [ ] 每样本热点 for 循环（无法向量化）是否已 numba 化？（`@nb.jit(nopython=True, cache=True)`，见 4.8）

### P2：非连续 Tensor 与冗余拷贝

- [ ] 是否有 `permute` 后立即 `view` 触发隐式 `contiguous()`？
- [ ] 是否有冗余的频繁 `contiguous()` 调用？
- [ ] 循环内是否有不变条件下的 reshape / `.to()` / 常开 profiling？（应外提或条件化，见 5.3）
- [ ] 是否有"保险式" `clone()`？（仅后续 inplace 修改且需隔离时才保留，全局搜 `clone()`/`contiguous()`/`cpu()` 逐个审查，见 5.4）
- [ ] 热路径中是否频繁 slice 后 `torch.cat` 拼回？（应改大线性合并 / 预分配 buffer + 切片写入，见 5.5）

### P2：小 Tensor + Kernel Launch

- [ ] 是否有 `nn.Sequential` 对小 tensor 逐个调用子模块？
- [ ] `forward` 中是否有 `torch.npu.synchronize()` 埋点？
- [ ] 是否有 for 循环内逐次 D2H/H2D（reshape 场景）？

### P1：数据流水线

- [ ] 是否有多类型分支处理可以用 numpy 统一？
- [ ] DataLoader worker 是否有单样本处理 > 4.6s 的慢函数？（导致 round-robin 周期性阻塞）
- [ ] `pre_filter` 中是否有 `[Point(x,y) for ...]` 逐个构造？（应改为 `shapely.points()` 批量构造）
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
- [ ] DataPreprocessor 中是否有逐图 `preprocess_img()` 循环？（应先 `stack/cat` 后批量处理，见 7.33）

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
- [ ] DataLoader 是否同时启用 `pin_memory=True` + `persistent_workers=True`？（`num_workers>0` 为前提；与 epoch 间改 dataset 的 resample hook 冲突时慎用后者，详见案例 7.34）

---

## 附录：影响评估总表

### 🔴 P0 关键（必须立即修复）— 21 个案例（含 1 个交叉引用）

| 案例 | 问题模式 | 预估收益 | 实测数据 |
|------|---------|---------|---------|
| 1.1 | `or`/`and`/`if` 对 0 维 tensor → 隐式 `.item()` | 9-17% | 4600 次 D2H/step = 1.4s |
| 1.2 | `.cpu().op().cuda()` 设备往返 | 5-10% | 70%+ 时间浪费在调度 |
| 1.4 | 循环内 `.item()` 逐元素取值 | 5-10% | N × 300μs |
| 1.8 | 循环内每层每步 D2H 取值再搬回（同步屏障叠加） | 23-29% | 同步 6024 → 849 次，172.6s → 9.0s |
| 2.1 | 嵌套循环逐个 `to_device` | 3-5% | 70+ 次 H2D/step |
| 3.1 | `torch.inverse` LU 分解低效 | 5-10% | 70%+ 调度开销 |
| 3.2 | `reshape`+`permute`+`flatten` 隐式拷贝 | 5-8% | reshape 热点 1.4s |
| 3.3 | `np.where` O(N×G) 全量扫描 | 5-8% | Straggler 8.4s vs 5.1s |
| 3.4 | 多维高级索引/散射 → AI_CPU 回退 | 40-46% | 94ms → 0.2ms/call，281s → 1.7s |
| 3.12 | `torch.inverse` 替换为 `ad_driving.cloud_solve_inv` 融合算子 | 5-10% | 消除 LU 分解多算子调度 |
| 3.13 | 小矩阵乘法合并为批量 matmul | 5-10% | 临时显存 ~0.6GB → ~0.12GB |
| 4.1 | `shapely` 逐点循环 vs 向量化 | 11-17% | 1.46s → 0.12-0.35s |
| 4.6 | `np.vectorize` 逐元素 Python 函数（伪向量化） | 110x+（理论值） | 100 万元素标签图 1-2s → ~10ms |
| 4.8 | 每样本热点纯 Python 循环（`numba.jit` 加速） | 100-1000x（理论值） | 10 万-100 万点/样本 |
| 6.1 | `nn.Sequential` 小 tensor Kernel Launch | 5-8% | Sequential 热点 1.4s |
| 6.3 | for 循环内逐次 D2H + H2D | 5-8% | 92 次同步阻塞 |
| 7.1 | `np.where` 全量扫描阻塞 DataLoader（同 3.3） | 5-8% | Straggler 8.4s vs 5.1s |
| 7.5 | DataLoader worker 慢 + round-robin 阻塞 | 11-17% | 周期性 17-25s 冲高 |
| 7.6 | `pre_filter` Point 批量构造缺失 | 9-12% | 2.03s → 0.23-0.46s |
| 7.20 | `num_workers=0` 单进程数据加载 | 10-20% | GPU 频繁等待 CPU |
| 7.24 | 大量小文件逐文件读取 IOPS 饱和 | 5-10% | 磁盘 IOPS 瓶颈 |

### 🟡 P1 重要（应尽快修复）— 53 个案例（含 2 个交叉引用）

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 1.3 | `torch.tensor().to(device)` 每次创建新 tensor | 1-3% |
| 1.5 | `forward` 中 `if x.isnan()` 判断 | 1-3% |
| 1.6 | `optimizer.step()` 前 `(grad==0).all()` 检查 | 1-2% |
| 1.7 | `torch.where` 条件来自 `.item()` 的 bool | 1-2% |
| 2.2 | DataLoader 未使用 `non_blocking=True` | 1-3% |
| 2.3 | DDP 梯度归约未启用 `gradient_as_bucket_view=True` | 2-5% |
| 3.5 | 多维 gather/scatter 算子映射差异（GatherV3 vs GatherElementsV2） | 视访问模式，~190x |
| 3.6 | 推理阶段 LoRA 分支未融合（每步冗余算子链） | 5-8% |
| 3.7 | Linear 层 `in_channels` 未 16 对齐 | 65倍（单层 13ms → 0.2ms） |
| 3.8 | `bev_pool_v2` 可升级为 `bev_pool_v3` | 视 n_ranks 规模 |
| 3.9 | 二元运算隐式广播 — NPU 物理复制小操作数 | 单次 ~10ms，多处累积 3-5% |
| 3.10 | `nn.Conv2d`/`nn.BatchNorm2d` 循环引起 TransData 转换 | 3-8%（循环内 N×4 次 TransData → 0） |
| 3.11 | `amax` dim 非末尾维度 → 反向 ReduceSum 标量慢路径 | 端到端 ~14ms |
| 3.14 | `nn.Conv2d` kernel_size=1/stride=1 优化为 Matmul | 1-5%（减少卷积调度开销） |
| 4.2 | 重复文件读取无缓存 | 3-5% |
| 4.3 | `FileNotFoundError` 异常路径 | 1-3% |
| 4.5 | Python `while` 循环可向量化 | 2-5% |
| 4.7 | `np.lexsort` 多键排序 → 合并一维索引单趟 `argsort` | 排序部分约 2-3x |
| 5.1 | `permute()` 后立即 `view()` 隐式拷贝 | 2-5% |
| 5.4 | 冗余 `clone()` 保险式拷贝（含 contiguous 审查） | 1-3% |
| 5.5 | 频繁 slice/cat 中间张量（QKV 合并 / KV Cache 预分配 / 多分支预分配写回） | 1-5% |
| 5.6 | 耗时较大的 transpose 未按前后调用关系消减（抵消对 / 转换上提 / 换布局无关写法） | 视张量规模与频次，2-5% |
| 6.2 | `forward` 中 `synchronize()` 埋点 | 3-5% |
| 6.4 | 合并多个 slice 取值（多次独立切片合成一次） | 1-3% |
| 6.5 | for 循环逐层小变换未合并 | 3-8% |
| 6.6 | 优化器未启用 `foreach=True` / `fused=True` | 2-5% |
| 7.2 | 静态文件重复读取无缓存（同 4.2） | 3-5% |
| 7.3 | `FileNotFoundError`（同 4.3） | 1-3% |
| 7.7 | STRtree 构建但未使用 | 3-5% |
| 7.8 | `poly.project(Point())` 列表推导（×3） | 2-4% |
| 7.9 | `np.roll()` O(N²) 旋转枚举（×3） | 2-4% |
| 7.10 | `interpolate(distance)` 列表推导 | 2-3% |
| 7.11 | O(n²) IoU 矩阵双重循环 | 3-5% |
| 7.12 | 路网 逐节点 contains/distance | 2-3% |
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
| 7.26 | `torch.where` + 索引赋值 → `masked_fill_` | 2-4% |
| 7.27 | 布尔索引 `tensor[mask]` masked 求和 → D2H 同步 | 1-3% |
| 7.28 | 变长序列未做 shape 分档 → 重编译与显存碎片 | 3-10% |
| 7.29 | 多维高级索引 `tensor[idx_grid]` 隐式 flatten | 2-8% |
| 7.30 | 循环内冗余 `reshape`（可与 permute 相互抵消） | 1-3% |
| 7.31 | `torch.bincount` 的 `minlength` 未显式转 int | 1-3% |
| 7.32 | 多维散射回写展开到元素级、写回离散 | 2-6% |
| 7.33 | DataPreprocessor 逐图预处理循环 | 3-8% |
| 7.34 | 未启用 pin_memory / persistent_workers（配置方法） | 1-3% + 1-2% |

### 🟢 P2 一般（有时间再修）— 5 个案例

| 案例 | 问题模式 | 预估收益 |
|------|---------|---------|
| 4.4 | 函数内部重复 `import` | < 1% |
| 5.2 | 频繁冗余 `contiguous()` 调用 | < 1% |
| 5.3 | 循环内冗余计算（循环不变量未外提） | < 1% |
| 7.4 | 多类型分支处理 `z` 坐标 | < 1% |
| 7.16 | 手动 `for i in range` 构建坐标 | < 1% |

### 🔵 专项：GPU→NPU 迁移改写（第八章）— 9 个方法

| 案例 | 方法 | 收益（原文口径） | 改动量 |
|------|------|-----------------|--------|
| 8.2 | 预计算消除冗余同步 | 同步 6024→849 次，172.6s→9.0s（实测） | 中 |
| 8.7 | 解三角矩阵专用算子替换 | 1.05→0.7ms（33%）、70→16ms（77%）（实测，直接替换） | **低** |
| 8.6 | batchmatmul → vector 计算 | 单算子 27ms；整网单步 -430ms（实测） | 中 |
| 8.5 | Cast 优化（统一 dtype） | 预期 3-5%（未复测） | 低 |
| 8.4 | advanced indexing → mask 运算 | 规避 AI_CPU 回退（同类 3.4 为 94ms→0.2ms/call） | 低 |
| 8.1 | mask 预计算 | 随层数 × step 线性放大（未量化） | 低 |
| 8.3 | `torch.matmul` → `mul + sum` | 提升 matmul 性能（未量化） | 低 |
| 8.8 | SyncBatchNorm 统计量算子替换 | 理论估算 ~3.5x（world_size=160，未整网复测；world_size ≤ 8 通常无感） | 中 |
| 8.9 | npu_fusion_attention 排布直通（BNSD → 与数据流一致的 SBH/BSH） | attention 段融合单算子 + 进出转置全消（预期，未整网复测；attention 密集 / 长序列模型按 🔴 P0 对待） | 中 |

> 落地顺序建议：8.7 / 8.6 / 8.8 / 8.9（算子级，收益最大、改动最小）→ 8.2 / 8.4（P0，消除回退与同步）
> → 8.1 / 8.3 / 8.5（写法级，需整网复测确认）。

### 🔵 专项：优化器配置与融合（第九章）— 3 个方法

| 案例 | 方法 | 收益（口径） | 改动量 |
|------|------|-------------|--------|
| 9.2 | torch AdamW `fused=True` | 优化器段耗时下降（理论，未实测） | **低（一行配置）** |
| 9.3 | NpuFusedAdamW + 融合梯度裁剪 | 优化器 + 裁剪段合计下降，NPU 融合上限更高（理论，未实测） | 中 |
| 9.1 | param_group 按 lr 合并 | 算子下发 N 组 → K 组，随参数数量放大（理论，未实测） | 中（改 `Optimizer.__init__`） |

---

> **案例总数**：82 个编号案例（79 独立 + 3 交叉引用）+ 第八章 9 个算子改写方法 = 共 91 项。其中第一~七章 79 个案例进入上方 P0/P1/P2 总表（🔴 P0: 21 个含 1 引用, 🟡 P1: 53 个含 2 引用, 🟢 P2: 5 个）；第八章 9 个改写方法、第九章 3 个优化器配置案例（🟡 P1）各见本章末速查表。
> **第八章新增来源**：GPU→NPU 迁移优化的 8 份实战记录逐字转录（覆盖检测、生成、分割等模型），收益数字保持原文口径。
