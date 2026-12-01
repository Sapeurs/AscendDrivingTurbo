# 参考文档索引 & 历史案例库

> 本文件为 L3 资源层索引，沉淀历史分析案例的关键经验。
> 仅在需要参考历史案例时加载，避免占用上下文窗口。

---

## 一、核心经验总结

### 1.1 日志迭代方法论

```
第 1 轮: 粗粒度定界
  → [STEP] 区分数据侧 vs 计算侧
  → [TRAIN_STEP_PROFILE] 区分 forward vs backward vs opt
  → 关键: 只用 2-3 个标签覆盖最大范围

第 2 轮: 细粒度定位
  → 基于第 1 轮结论，定向添加日志
  → forward 慢 → [FORWARD_TASK] / [FORWARD_HOOK]
  → backward 慢 → [BACKWARD_SPLIT] / [DDP_BUCKET]
  → 数据慢 → [WORKER SLOW] / [WORKER TASK DETAIL]

第 3 轮: 函数级定位
  → 基于第 2 轮结论，精确定位到函数/transform
  → [TASK_TRANSFORMS] → [PARSE_LABEL] → label_filter

第 N 轮: 验证优化效果
  → 修改代码后重新训练
  → 对比优化前后的相同指标
```

### 1.2 假设驱动分析流程

```
观察现象（如: 30步周期性冲高）
  ↓
提出假设（如: SOAP precondition 触发）
  ↓
设计验证日志（如: [SOAP_PROFILE]）
  ↓
训练收集日志
  ↓
分析验证
  ├─ 假设成立 → 基于结论优化
  └─ 假设推翻 → 提出新假设 → 回到"设计验证日志"
```

**关键教训**:
- SOAP precondition 周期假设 → 被 AdamW 对照实验推翻
- ACLNN cache miss 假设 → 被环境变量调优实验推翻
- 高 loss 导致 backward 冲高假设 → 被"低 loss 也冲高"的数据推翻
- **每次推翻都缩小了搜索空间，不是浪费**

### 1.3 NPU 环境特殊经验

| 经验 | 详情 |
|------|------|
| forward_hook 受限 | NPU 异步流水线不兼容 register_forward_hook，会导致同步超时 |
| register_comm_hook 不支持 | NPU 不支持 DDP comm_hook 替换 |
| ACLNN 日志级别 | `ASCEND_GLOBAL_LOG_LEVEL=1` 会导致 25s+/step，不可用 |
| ACLNN_CACHE_LIMIT | 增大缓存对 forward 冲高频率无影响 |
| SKIP_STEP 跨 rank 副作用 | `all_reduce(MAX)` 取多卡最高 loss，导致所有卡都 skip |

### 1.4 反复确认的结论

| 结论 | 说明 |
|------|------|
| DDP allreduce 通信不是瓶颈 | 多轮实验反复确认 |
| allreduce_tail ≈ 0（与 autograd 完全重叠） | 多轮实验反复确认 |
| clip_grad 不是冲高源 | 两轮实验确认 |
| sync_after = 0（NPU 异步尾巴不是问题） | 两轮实验确认 |

---

## 二、关键代码修改模式

### 2.1 monkey-patch 模式（推荐）

```python
# 保存原始方法
_orig_method = SomeClass.some_method

# 定义替换方法
def _patched_method(self, *args, **kwargs):
    _t0 = time.time()
    result = _orig_method(self, *args, **kwargs)
    _dt = time.time() - _t0
    if _dt > threshold:
        print(f"[TAG] ...")
    return result

# 替换
SomeClass.some_method = _patched_method
```

### 2.2 采样步控制模式

```python
# 计数器
if not hasattr(self, '_cnt'):
    self._cnt = 0
self._cnt += 1

# 采样控制: 每 N 步 或 超过阈值
_do_log = (self._cnt % SAMPLE_INTERVAL == 0 or value > SLOW_THRESHOLD)

# rank 0 打印
if rank == 0 and _do_log:
    print(f"[TAG] ...")
```

### 2.3 自适应 sync 模式

```python
_sync = (torch.npu.synchronize
         if hasattr(torch, 'npu') and torch.npu.is_available()
         else (torch.cuda.synchronize
               if torch.cuda.is_available()
               else (lambda: None)))
```

### 2.4 异常保护模式

```python
try:
    # 诊断代码
    _value = compute_diagnostic_value()
    if _value > threshold:
        print(f"[TAG] value={_value}")
except Exception:
    pass  # 诊断代码失败不影响训练
```

---

## 三、队列耗尽定界案例

> 队列耗尽是训练中常见的性能问题，但根因可能不同。本章通过典型案例，
> 展示如何利用 Skill 06 的日志体系定界**队列写入不及** vs **训练计算慢导致队列饱和**。

---

### 3.1 队列监控日志标签

在进行定界分析前，先了解队列相关的日志标签：

| 日志标签 | 触发条件 | 关键字段 | 作用 |
|---------|---------|---------|------|
| `[QUEUE_DEPTH]` | `data_load > 0.5s` | `EXHAUSTED=True/False`, `qsize`, `pending`, `nw`, `pf` | **检测队列是否耗尽** |
| `[PREFETCH HEALTH]` | 每 5 步 | `health=OK/LOW/STARVED`, `fill`, `starve_total`, `pf_max` | **判断队列健康状态** |
| `[QUEUE PUT SLOW]` | `put 耗时 > 0.5s` | `pid`, `blocked` | Worker 写入队列慢 |
| `[QUEUE GET SLOW]` | `get 耗时 > 0.5s` | `pid`, `blocked` | 主进程从队列读取慢 |
| `[QUEUE STATE]` | 每 20 步 | `rcvd`, `send`, `pending`, `outstanding`, `nw`, `pf`, `active_workers` | 队列状态快照 |
| `[QUEUE TREND]` | 每 20 步 | `step_range`, `pending_min/max/avg`, `trend=drain/stable` | 队列趋势 |
| `[DL GET_DATA BLOCKED]` | `等待时间 > 3s` | `wait`, `rcvd`, `send`, `pending`, `outstanding`, `qsize=0` | DataLoader 因队列空而阻塞 |

**队列耗尽时的典型日志输出**：

```
[QUEUE_DEPTH] rank= 0 step=  100 data_load=2.20s qsize=0 pending=0 EXHAUSTED=True rcvd=100 send=108 outstanding=8 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[1, 1, 1, 1, 1, 1, 1, 1]
[PREFETCH HEALTH] rank= 0 step=  100 nw=8 pf=2 pf_max=16 | pending[min=0 max=2 avg=0.4] qsize[min=0 max=1 avg=0.2] fill=2% health=STARVED starve_total=15/100
[DL GET_DATA BLOCKED] rank= 0 wait=5.90s rcvd=100 send=108 pending=8 outstanding=8 qsize=0
```

---

### 3.2 定界决策树

```
第一层：看 [STEP] 日志
  ├─ data_load >> 1s → 【数据侧问题】
  │   └─ 看 [PREFETCH HEALTH]
  │       ├─ health=STARVED → 队列饥饿
  │       │   └─ 看 [QUEUE_DEPTH] EXHAUSTED=True?
  │       │       ├─ YES → worker 生产跟不上消费
  │       │       │   └─ 看 [WORKER DIAG]
  │       │       │       ├─ fetch 高, idle 低 → Worker 数据处理慢（案例 A）
  │       │       │       │   └─ [WORKER SLOW] 看 pio vs task
  │       │       │       │       ├─ task >> pio → 计算密集 → [WORKER TASK DETAIL]
  │       │       │       │       └─ pio > 3s → 磁盘 IO 问题
  │       │       │       ├─ idle 高 → DDP barrier 反向阻塞（特殊场景）
  │       │       │       └─ put 高 → 队列满背压
  │       │       └─ NO → 队列容量不足（prefetch_factor 过小）
  │       └─ health=OK → 首次等待或间歇性阻塞
  │
  └─ train >> 正常 → 【计算侧问题】
      └─ 看 [TRAIN_STEP_PROFILE]
          ├─ forward/backward 高 → 训练计算慢
          └─ 队列状态
              ├─ [QUEUE_DEPTH] qsize 接近 nw×pf 且 pending 打满 → 队列满（案例 B）
              │   └─ [QUEUE PUT SLOW] blocked 高 → 主进程消费不及时
              └─ [QUEUE_DEPTH] qsize=0 → 队列空（但 train 高？矛盾，需重新分析）
```

---

### 3.3 案例 A：队列写入不及导致耗尽（Worker 生产不足）

#### 场景描述

训练过程中出现频繁的 `data_load` 偏高，队列经常耗尽，DataLoader 等待时间长。

#### 日志证据

```
# 队列状态：耗尽
[QUEUE_DEPTH] rank= 0 step=  100 data_load=2.20s qsize=0 pending=0 EXHAUSTED=True rcvd=100 send=108 outstanding=8 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[1, 1, 1, 1, 1, 1, 1, 1]
[QUEUE_DEPTH] rank= 0 step=  101 data_load=1.80s qsize=1 pending=0 EXHAUSTED=True rcvd=101 send=109 outstanding=8 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[1, 1, 1, 1, 1, 1, 1, 1]
[QUEUE_DEPTH] rank= 0 step=  102 data_load=2.60s qsize=0 pending=1 EXHAUSTED=True rcvd=102 send=110 outstanding=8 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[1, 1, 1, 1, 1, 1, 1, 1]

# 队列健康状态：饥饿
[PREFETCH HEALTH] rank= 0 step=  100 nw=8 pf=2 pf_max=16 | pending[min=0 max=2 avg=0.4] qsize[min=0 max=1 avg=0.2] fill=2% health=STARVED starve_total=15/100

# DataLoader 阻塞
[DL GET_DATA BLOCKED] rank= 0 wait=5.90s rcvd=100 send=108 pending=8 outstanding=8 qsize=0
[DL GET_DATA BLOCKED] rank= 0 wait=5.40s rcvd=101 send=109 pending=8 outstanding=8 qsize=0

# Worker 状态：忙碌（fetch 高，idle 低）
[WORKER DIAG] lr=0 wid=1 pid=12345 iter=  100 idx=  1234 pf_idx=2 idx_wait=0.100s fetch=2.200s put=0.300s total=2.600s idle=0.100s
[WORKER DIAG] lr=0 wid=2 pid=12346 iter=  100 idx=  1235 pf_idx=2 idx_wait=0.200s fetch=2.500s put=0.300s total=3.000s idle=0.100s
[WORKER DIAG] lr=0 wid=3 pid=12347 iter=  100 idx=  1236 pf_idx=2 idx_wait=0.100s fetch=2.000s put=0.300s total=2.400s idle=0.200s

# Worker 慢日志：数据处理慢
[WORKER SLOW] rank=0 pid=12345 idx= 1234 getinfo=0.10s pio=0.20s task=2.20s pack=0.00s total=2.50s
[WORKER SLOW] rank=0 pid=12346 idx= 1235 getinfo=0.10s pio=0.30s task=2.40s pack=0.00s total=2.80s

# Worker 任务明细：具体处理环节慢
[WORKER TASK DETAIL] rank=0 pid=12345 idx=1234 task=2.20s breakdown=[load_image=0.30s normalize=0.10s augment=1.80s]
[WORKER TASK DETAIL] rank=0 pid=12346 idx=1235 task=2.40s breakdown=[load_image=0.40s normalize=0.10s augment=1.90s]

# Pipeline 级耗时
[TASK_TRANSFORMS] rank= 0 pid= 12345 idx= 1234 pipeline=lane_data total=2.20s breakdown=[load_image=0.30s normalize=0.10s augment=1.80s]

# Transform 级耗时
[IO DETAIL] pid=12345 transform=PhotoMetricDistortion time=1.50s
```

#### 定界分析

**分析步骤**：

1. **确认队列耗尽**
   - `[QUEUE_DEPTH] EXHAUSTED=True` → 队列确实耗尽
   - `[PREFETCH HEALTH] health=STARVED` → 队列饥饿

2. **确认 Worker 状态**
   - `[WORKER DIAG] fetch=2.2s, idle=0.1s` → Worker 在忙（fetch 高），不是闲置
   - `[WORKER DIAG] put=0.3s` → 写入队列本身不慢

3. **确认 Worker 慢在数据处理**
   - `[WORKER SLOW] task=2.2s, pio=0.2s` → task 远大于 pio，说明是计算密集
   - `[WORKER TASK DETAIL] lane_data_pipeline=2.0s` → 具体是 lane_data_pipeline 慢

4. **下钻到具体 transform**
   - `[TASK_TRANSFORMS] augment=1.5s` → augment transform 慢
   - `[IO DETAIL] transform=augment time=1.5s` → 确认是 augment 这个 transform

#### 结论

**根因**：Worker 数据处理慢（具体是 augment transform 耗时 1.5s），生产速度跟不上消费速度，导致队列耗尽。

**证据链**：
```
队列耗尽 (EXHAUSTED=True)
  + Worker 忙碌 (fetch=2.2s, idle=0.1s)
  + Worker 数据处理慢 (task=2.2s >> pio=0.2s)
  + 具体 pipeline 慢 (lane_data_pipeline=2.0s)
  + 具体 transform 慢 (augment=1.5s)
  → 根因：augment transform 计算密集，Worker 生产不足
```

**优化方向**：
- 优化 augment transform 算法（向量化、缓存、并行）
- 减少不必要的增强操作
- 增加 worker 数（但需注意 CPU 竞争）
- 考虑预计算或使用更轻量级的增强策略

---

### 3.4 案例 B：训练计算慢导致队列饱和（主进程消费不及时）

#### 场景描述

训练过程中 `data_load` 很低（< 0.1s），但队列经常满，Worker 闲置等待，整体 step_time 偏高。

#### 日志证据

```
# 队列状态：满但不是空
[QUEUE_DEPTH] rank= 0 step=  100 data_load=0.05s qsize=16 pending=16 EXHAUSTED=False rcvd=84 send=100 outstanding=16 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[2, 2, 2, 2, 2, 2, 2, 2]
[QUEUE_DEPTH] rank= 0 step=  101 data_load=0.04s qsize=16 pending=15 EXHAUSTED=False rcvd=85 send=100 outstanding=15 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[2, 2, 2, 2, 2, 2, 2, 1]
[QUEUE_DEPTH] rank= 0 step=  102 data_load=0.06s qsize=15 pending=16 EXHAUSTED=False rcvd=84 send=100 outstanding=16 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[2, 2, 2, 2, 2, 2, 2, 2]

# 队列健康状态：正常（不饥饿）
[PREFETCH HEALTH] rank= 0 step=  100 nw=8 pf=2 pf_max=16 | pending[min=12 max=16 avg=15.2] qsize[min=10 max=16 avg=14.1] fill=95% health=OK starve_total=0/100

# 队列写入慢（因为队列满）
[QUEUE PUT SLOW] pid=12345 blocked=1.40s
[QUEUE PUT SLOW] pid=12346 blocked=1.80s

# 训练计算慢
[TRAIN_STEP_PROFILE] rank=0 step=100 preproc=0.05s forward=4.00s parse_loss=0.10s backward=4.90s opt_step=0.20s zero_grad=0.05s total=9.30s
[TRAIN_STEP_PROFILE] rank=0 step=101 preproc=0.05s forward=4.20s parse_loss=0.10s backward=5.10s opt_step=0.20s zero_grad=0.05s total=9.70s

# Step 分解：train 远大于 data_load
[STEP] rank= 0 step=  100 iter=  100 epoch=1 before=0.050s train=8.80s after=0.050s total=8.90s data_load=0.090s gpu_idle=0.020s sync_after=0.010s
[STEP] rank= 0 step=  101 iter=  101 epoch=1 before=0.050s train=9.30s after=0.050s total=9.40s data_load=0.110s gpu_idle=0.020s sync_after=0.010s

# Worker 状态：闲置等待（idle 高）
[WORKER DIAG] lr=0 wid=1 pid=12345 iter=  100 idx=  1234 pf_idx=2 idx_wait=0.100s fetch=0.300s put=1.400s total=1.800s idle=5.900s
[WORKER DIAG] lr=0 wid=2 pid=12346 iter=  100 idx=  1235 pf_idx=2 idx_wait=0.100s fetch=0.300s put=1.800s total=2.200s idle=6.300s
[WORKER DIAG] lr=0 wid=3 pid=12347 iter=  100 idx=  1236 pf_idx=2 idx_wait=0.200s fetch=0.200s put=1.300s total=1.700s idle=5.400s

# Forward 子模块耗时（预留标签：目标工程有对应埋点时出现）
[FORWARD_HOOK] rank=0 step=100 top5_modules: backbone=1.40s neck=0.50s head1=0.90s head2=0.80s head3=0.30s
```

#### 定界分析

**分析步骤**：

1. **确认队列满但不饥饿**
   - `[QUEUE_DEPTH] qsize=20, capacity=20` → 队列满
   - `[PREFETCH HEALTH] health=OK, starve_steps=0` → 队列不饥饿

2. **确认队列写入被阻塞**
   - `[QUEUE PUT SLOW] blocked=1.4s, qsize=20, capacity=20` → Worker 写入慢（因为队列满）

3. **确认训练计算慢**
   - `[TRAIN_STEP_PROFILE] forward=4.0s, backward=4.9s` → 训练计算慢
   - `[STEP] data_load=0.09s, train=8.8s` → train 远大于 data_load（约百倍）

4. **确认 Worker 闲置**
   - `[WORKER DIAG] fetch=0.3s, idle=5.9s` → Worker 数据处理快（fetch 低），但闲置等待（idle 高）
   - `[WORKER DIAG] put=1.4s` → 写入队列被阻塞（因为队列满）

5. **下钻到具体子模块**
   - `[FORWARD_HOOK] backbone=1.4s, head1=0.9s, head2=0.8s` → backbone 和 head 计算量大

#### 结论

**根因**：训练计算慢（forward=4.0s, backward=4.9s），主进程消费不及时，队列饱和后 Worker 被阻塞。

**证据链**：
```
队列满 (qsize=capacity=20)
  + 队列不饥饿 (health=OK, starve_steps=0)
  + 队列写入被阻塞 (QUEUE PUT SLOW blocked=1.4s)
  + 训练计算慢 (forward=4.0s, backward=4.9s, train=8.8s >> data_load=0.09s)
  + Worker 闲置等待 (idle=5.9s, fetch=0.3s)
  → 根因：训练计算慢，主进程消费不及时，队列饱和
```

**优化方向**：
- 优化 forward 计算（减少 backbone/head 计算量、使用更高效的算法）
- 优化 backward 计算（gradient accumulation、减少 allreduce 频率）
- 增大队列容量（prefetch_factor）吸收波动（但这只是缓解，不是根治）
- 考虑使用混合精度训练加速计算

---

### 3.5 案例 C：DDP Barrier 反向阻塞（特殊场景）

#### 场景描述

Worker 大量闲置，但队列有数据且健康。表面看像是数据侧问题，但实际是 DDP 通信导致的反向阻塞。

#### 日志证据

```
# 队列状态：有数据，不耗尽
[QUEUE_DEPTH] rank= 0 step=  100 data_load=0.05s qsize=10 pending=12 EXHAUSTED=False rcvd=88 send=100 outstanding=12 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[2, 2, 2, 2, 2, 2, 1, 1]
[QUEUE_DEPTH] rank= 0 step=  101 data_load=0.04s qsize=12 pending=10 EXHAUSTED=False rcvd=90 send=100 outstanding=10 nw=8 pf=2 active_workers=8/8 tasks_per_worker=[2, 2, 2, 2, 1, 1, 1, 1]

# 队列健康状态：正常
[PREFETCH HEALTH] rank= 0 step=  100 nw=8 pf=2 pf_max=16 | pending[min=8 max=14 avg=11.3] qsize[min=8 max=14 avg=11.0] fill=71% health=OK starve_total=0/100

# Worker 状态：大量闲置
[WORKER DIAG] lr=0 wid=1 pid=12345 iter=  100 idx=  1234 pf_idx=2 idx_wait=0.100s fetch=0.300s put=0.100s total=0.500s idle=30.000s
[WORKER DIAG] lr=0 wid=2 pid=12346 iter=  100 idx=  1235 pf_idx=2 idx_wait=0.100s fetch=0.300s put=0.100s total=0.500s idle=33.000s
[WORKER DIAG] lr=0 wid=3 pid=12347 iter=  100 idx=  1236 pf_idx=2 idx_wait=0.200s fetch=0.200s put=0.100s total=0.500s idle=26.000s

# 跨 rank 不均衡
[CROSS-RANK SPIKE] step=100 times=[18.2, 14.5, 10.2, 10.8, 12.2, 13.8, 10.6, 11.4] max=18.20s min=10.20s ratio=1.78x
[CROSS-RANK SPIKE] step=101 times=[19.2, 15.0, 10.6, 11.0, 12.6, 14.2, 10.8, 11.8] max=19.20s min=10.60s ratio=1.81x

# Step 分解：train 高
[STEP] rank= 0 step=  100 iter=  100 epoch=1 before=0.100s train=17.00s after=0.100s total=17.30s data_load=0.100s gpu_idle=0.020s sync_after=0.010s

# Backward 跨 rank 不均衡（预留标签：目标工程有对应埋点时出现）
[BACKWARD_BARRIER] rank=0 step=100 max=5.9s min=4.2s gap=1.7s straggler_rank=0
[BACKWARD_BARRIER] rank=0 step=101 max=6.3s min=4.5s gap=1.8s straggler_rank=0
```

#### 定界分析

**分析步骤**：

1. **确认队列有数据且健康**
   - `[QUEUE_DEPTH] qsize=10, capacity=20` → 队列有数据
   - `[PREFETCH HEALTH] health=OK` → 队列健康

2. **确认 Worker 大量闲置**
   - `[WORKER DIAG] idle=30.0s` → Worker 大量闲置
   - `[WORKER DIAG] fetch=0.3s` → Worker 数据处理快（不是数据处理慢）
   - `[WORKER DIAG] put=0.1s` → 写入队列快（不是队列背压）

3. **确认跨 rank 不均衡**
   - `[CROSS-RANK SPIKE] ratio=1.78` → 跨 rank 不均衡
   - `[BACKWARD_BARRIER] gap=1.7s, straggler_rank=0` → backward 有 straggler rank

4. **推断根因**
   - Worker 完成数据处理后等待主进程消费
   - 主进程被 DDP allreduce barrier 阻塞（等待其他 rank）
   - 这是 DDP 训练的固有现象，非数据侧问题

#### 结论

**根因**：DDP barrier 反向阻塞。Worker 完成数据处理后等待主进程消费，但主进程被 DDP allreduce barrier 阻塞。

**证据链**：
```
队列有数据且健康 (qsize=10, health=OK)
  + Worker 大量闲置 (idle=30.0s, fetch=0.3s)
  + 跨 rank 不均衡 (CROSS-RANK SPIKE ratio=1.78)
  + Backward 有 straggler (BACKWARD_BARRIER gap=1.7s, straggler_rank=0)
  → 根因：DDP barrier 反向阻塞，非数据侧问题
```

**优化方向**：
- 优化 backward（减少 allreduce 时间）→ 看 `[BACKWARD_SPLIT]`
- 增大队列容量（prefetch_factor）吸收波动
- gradient accumulation 减少 allreduce 频率
- 检查 straggler rank 硬件状态（如果 straggler_rank 固定）
- 优化 sampler 数据均衡（如果 straggler_rank 随机）

**注意**：此模式下增加 worker 数无效果（瓶颈不在数据生产）。

---

### 3.6 三种队列问题场景对比

| 场景 | 队列状态 | Worker 状态 | 训练计算 | 根因 | 优化方向 |
|------|---------|------------|---------|------|---------|
| **案例 A**: 队列写入不及 | `qsize=0, EXHAUSTED=True`<br>`health=STARVED` | `fetch 高, idle 低`<br>Worker 忙碌 | `data_load 高`<br>`train 正常` | Worker 数据处理慢，生产不足 | 优化 transform/ pipeline |
| **案例 B**: 训练计算慢导致队列饱和 | `qsize=capacity`<br>`health=OK` | `idle 高, fetch 低`<br>Worker 闲置 | `forward/backward 高`<br>`train >> data_load` | 训练计算慢，主进程消费不及时 | 优化 forward/backward |
| **案例 C**: DDP barrier 反向阻塞 | `qsize=正常`<br>`health=OK` | `idle 极高`<br>Worker 大量闲置 | `train 高`<br>`CROSS-RANK SPIKE ratio 高` | DDP allreduce 阻塞，主进程被其他 rank 拖慢 | 优化 backward/通信 |

---

### 3.7 定界要点总结

**关键原则**：

1. **队列耗尽 ≠ Worker 慢**
   - 队列耗尽可能是 Worker 生产不足（案例 A）
   - 也可能是训练计算慢导致队列饱和（案例 B）
   - 还可能是 DDP 通信阻塞（案例 C）

2. **Worker idle 高 ≠ 数据侧问题**
   - Worker idle 高可能是因为 DDP barrier 反向阻塞（案例 C）
   - 需要结合 `[CROSS-RANK SPIKE]` 和 `[BACKWARD_BARRIER]` 判断

3. **队列满 ≠ 队列健康**
   - 队列满（`qsize` 接近 `nw×pf`）但 `health=OK` 说明是训练计算慢
   - 队列满且 `health=STARVED` 说明是间歇性饥饿

4. **组合分析是关键**
   - 单个日志标签可能误导
   - 需要组合 `[QUEUE_*]` + `[WORKER DIAG]` + `[TRAIN_STEP_PROFILE]` + `[STEP]` 综合判断

**定界检查清单**：

```
□ 队列是否耗尽？ → [QUEUE_DEPTH] EXHAUSTED
□ 队列是否饥饿？ → [PREFETCH HEALTH] health
□ Worker 忙碌还是闲置？ → [WORKER DIAG] fetch vs idle
□ 训练计算慢吗？ → [TRAIN_STEP_PROFILE] forward/backward
□ data_load vs train？ → [STEP] data_load vs train
□ 跨 rank 均衡吗？ → [CROSS-RANK SPIKE] ratio
□ Backward 有 straggler 吗？ → [BACKWARD_BARRIER] gap
```
