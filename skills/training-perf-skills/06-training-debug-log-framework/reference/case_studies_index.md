# 参考文档索引 & 历史案例库

> 本文件为 L3 资源层索引，记录历史分析案例（001-017 号文档）的关键经验。
> 仅在需要参考历史案例时加载，避免占用上下文窗口。

---

## 一、历史案例索引

| 编号 | 标题 | 日期 | 核心内容 | 关键经验 |
|------|------|------|----------|----------|
| 001 | 30步周期性train_total波动根因分析 | 0810 | 提出 SOAP precondition 30步周期假设；设计第一轮日志方案 | 假设驱动的分析方法：先假设→加日志验证→推翻/确认 |
| 002 | onemodel训练每30步周期性冲高根因分析 | 0810 | 进一步验证 SOAP 假设，扩展分析范围 | 周期性冲高不一定来自优化器 |
| 003 | 8机128die周期性冲高根因分析 | 0810 | 多机场景下的冲高分析 | 多机 vs 单机对比是有效的定界手段 |
| 004 | P0日志加插修改明细 | 0810 | 第一轮日志注入的完整代码 diff | monkey-patch 模式、采样步控制、rank 0 打印 |
| 005 | 8机vs1机baseline耗时差异分析 | 0810 | 8机比1机慢 +2.9s 的初步分析 | forward 差异 +0.7s，backward 差异 +1.7s |
| 006 | 1机AdamW训练冲高根因分析 | 0810 | **推翻 SOAP 假设**：AdamW 也有冲高 | 假设推翻是正常流程，不浪费 |
| 007 | 第二轮加插日志方案 | 0810 | 6 个新日志标签的设计与实现 | forward_hook、comm_hook、grad_norm、backward_split |
| 008 | 1机加插日志验证分析 | 0810 | 1机 16Die 验证结果 | 100% backward 冲高来自 autograd，allreduce_tail≈0 |
| 009 | 1机vs8机全量日志对比分析 | 0810 | 全量对比分析 | DDP allreduce 通信不是瓶颈（四次确认） |
| 009-S1 | 冲高根因拆解 | 0810 | 样本复杂度波动假设 | forward 冲高的时间聚集性（38% gap≤3 内再次出现） |
| 010 | 下一轮训练修改清单 | 0810 | 修改计划 | 从日志分析到代码修改的过渡 |
| 011 | 基于MOD_DIAG新日志的对比分析 | 0810 | 模型类型变更导致工具受限 | NPU 不支持 forward_hook 异步流水线 |
| 012 | FORWARD_HOOK适配修改总结 | 0810 | hook 方案失败总结 | NPU 环境的 hook 限制 |
| 013 | NPU ACLNN内核缓存周期性刷新分析 | 0811 | ACLNN cache miss 假设 | 环境变量调优方法 |
| 013-R1 | 周期性冲高修正分析 | 0811 | 修正分析 | 假设迭代修正的流程 |
| 014 | ACLNN_PRINT_LEVEL性能影响分析 | 0811 | 日志级别对性能的影响 | ASCEND_GLOBAL_LOG_LEVEL 不可用（30s+/step） |
| 015 | ACLNN_Event日志验证分析 | 0811 | 进一步验证 | LOSS_CLAMP/SKIP_STEP 机制设计 |
| 016 | 第二轮验证总结 | 0811 | SKIP_STEP 阻断 69% 训练的问题 | 跨 rank all_reduce(MAX) 的副作用 |
| 017 | 001-016综合总结 | 0811 | 16 篇文档的综合总结 | 8 次假设推翻、3 大核心问题、唯一有效路径 |
| 38 | 训练日志关键标签字段说明手册 | - | 所有 DEBUG 日志标签的完整说明 | 字段含义、触发条件、诊断技巧 |
| 39 | 训练性能瓶颈快速定界指南 | - | 性能定界决策树 | 5 层下钻、8 个必看日志、5 种结论模板 |

---

## 二、核心经验总结

### 2.1 日志迭代方法论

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
  → [LD_TRANSFORMS] → [PARSE_LABEL] → filter_process

第 N 轮: 验证优化效果
  → 修改代码后重新训练
  → 对比优化前后的相同指标
```

### 2.2 假设驱动分析流程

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
- 001-006: SOAP 假设 → 被 AdamW 实验推翻
- 013-016: ACLNN cache miss 假设 → 被环境变量实验推翻
- 015-016: 高 loss 导致 backward 冲高 → 被低 loss 也冲高的数据推翻
- **每次推翻都缩小了搜索空间，不是浪费**

### 2.3 NPU 环境特殊经验

| 经验 | 详情 |
|------|------|
| forward_hook 受限 | NPU 异步流水线不兼容 register_forward_hook，会导致同步超时 |
| register_comm_hook 不支持 | NPU 不支持 DDP comm_hook 替换 |
| ACLNN 日志级别 | `ASCEND_GLOBAL_LOG_LEVEL=1` 会导致 30s+/step，不可用 |
| ACLNN_CACHE_LIMIT | 增大缓存对 forward 冲高频率无影响 |
| SKIP_STEP 跨 rank 副作用 | `all_reduce(MAX)` 取 16 卡最高 loss，导致所有卡都 skip |

### 2.4 反复确认的结论

| 结论 | 确认次数 | 文档 |
|------|----------|------|
| DDP allreduce 通信不是瓶颈 | 4 次 | 008/009/011/012 |
| allreduce_tail ≈ 0（与 autograd 完全重叠） | 4 次 | 008/009/011/012 |
| clip_grad 不是冲高源 | 2 次 | 008/016 |
| sync_after = 0（NPU 异步尾巴不是问题） | 2 次 | 006/008 |

---

## 三、关键代码修改模式

### 3.1 monkey-patch 模式（推荐）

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

### 3.2 采样步控制模式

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

### 3.3 自适应 sync 模式

```python
_sync = (torch.npu.synchronize
         if hasattr(torch, 'npu') and torch.npu.is_available()
         else (torch.cuda.synchronize
               if torch.cuda.is_available()
               else (lambda: None)))
```

### 3.4 异常保护模式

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

## 四、队列耗尽定界案例

> 队列耗尽是训练中常见的性能问题，但根因可能不同。本章通过两个典型案例，
> 展示如何利用 Skill 06 的日志体系定界**队列写入不及** vs **训练计算慢导致队列饱和**。

---

### 4.1 队列监控日志标签

在进行定界分析前，先了解队列相关的日志标签：

| 日志标签 | 触发条件 | 关键字段 | 作用 |
|---------|---------|---------|------|
| `[QUEUE_DEPTH]` | 每个采样步 | `EXHAUSTED=True/False`, `qsize`, `capacity` | **检测队列是否耗尽** |
| `[PREFETCH HEALTH]` | epoch 结束时 | `health=OK/STARVED/EXHAUSTED`, `starve_steps`, `exhausted_steps` | **判断队列健康状态** |
| `[QUEUE PUT SLOW]` | `put 耗时 > 0.5s` | `blocked=耗时`, `qsize`, `capacity` | Worker 写入队列慢 |
| `[QUEUE GET SLOW]` | `get 耗时 > 阈值` | `blocked=耗时`, `qsize` | 主进程从队列读取慢 |
| `[QUEUE STATE]` | 周期性打印 | `qsize`, `capacity`, `usage_pct` | 队列状态快照 |
| `[QUEUE TREND]` | 周期性打印 | `trend=INCREASING/STABLE/DECREASING` | 队列趋势 |
| `[DL GET_DATA BLOCKED]` | `等待时间 > 3s` | `wait=等待时间`, `qsize=0` | DataLoader 因队列空而阻塞 |

**队列耗尽时的典型日志输出**：

```
[QUEUE_DEPTH] rank=0 step=100 qsize=0 capacity=20 usage_pct=0% EXHAUSTED=True
[PREFETCH HEALTH] rank=0 epoch=1 health=STARVED starve_steps=15 exhausted_steps=20 total_steps=100
[DL GET_DATA BLOCKED] rank=0 rcvd=100 wait=5.2s qsize=0 workers_alive=8
```

---

### 4.2 定界决策树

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
              ├─ [QUEUE_DEPTH] qsize=capacity → 队列满（案例 B）
              │   └─ [QUEUE PUT SLOW] blocked 高 → 主进程消费不及时
              └─ [QUEUE_DEPTH] qsize=0 → 队列空（但 train 高？矛盾，需重新分析）
```

---

### 4.3 案例 A：队列写入不及导致耗尽（Worker 生产不足）

#### 场景描述

训练过程中出现频繁的 `data_load` 偏高，队列经常耗尽，DataLoader 等待时间长。

#### 日志证据

```
# 队列状态：耗尽
[QUEUE_DEPTH] rank=0 step=100 qsize=0 capacity=20 usage_pct=0% EXHAUSTED=True
[QUEUE_DEPTH] rank=0 step=101 qsize=0 capacity=20 usage_pct=0% EXHAUSTED=True
[QUEUE_DEPTH] rank=0 step=102 qsize=1 capacity=20 usage_pct=5% EXHAUSTED=True

# 队列健康状态：饥饿
[PREFETCH HEALTH] rank=0 epoch=1 health=STARVED starve_steps=15 exhausted_steps=20 total_steps=100

# DataLoader 阻塞
[DL GET_DATA BLOCKED] rank=0 rcvd=100 wait=5.2s qsize=0 workers_alive=8
[DL GET_DATA BLOCKED] rank=0 rcvd=101 wait=4.8s qsize=0 workers_alive=8

# Worker 状态：忙碌（fetch 高，idle 低）
[WORKER DIAG] worker_pid=12345 fetch=2.5s idx_wait=0.1s idle=0.1s put=0.3s
[WORKER DIAG] worker_pid=12346 fetch=2.8s idx_wait=0.2s idle=0.1s put=0.3s
[WORKER DIAG] worker_pid=12347 fetch=2.3s idx_wait=0.1s idle=0.2s put=0.3s

# Worker 慢日志：数据处理慢
[WORKER SLOW] worker_pid=12345 total=2.8s pio=0.2s task=2.5s getinfo=0.1s pack=0.0s
[WORKER SLOW] worker_pid=12346 total=3.1s pio=0.3s task=2.7s getinfo=0.1s pack=0.0s

# Worker 任务明细：具体 pipeline 慢
[WORKER TASK DETAIL] worker_pid=12345 task=2.5s ld_data_pipeline=2.3s other_pipeline=0.2s
[WORKER TASK DETAIL] worker_pid=12346 task=2.7s ld_data_pipeline=2.5s other_pipeline=0.2s

# Pipeline 级耗时
[LD_TRANSFORMS] worker_pid=12345 total=2.3s load_image=0.3s normalize=0.1s augment=1.8s

# Transform 级耗时
[IO DETAIL] worker_pid=12345 transform=augment time=1.8s
```

#### 定界分析

**分析步骤**：

1. **确认队列耗尽**
   - `[QUEUE_DEPTH] EXHAUSTED=True` → 队列确实耗尽
   - `[PREFETCH HEALTH] health=STARVED` → 队列饥饿

2. **确认 Worker 状态**
   - `[WORKER DIAG] fetch=2.5s, idle=0.1s` → Worker 在忙（fetch 高），不是闲置
   - `[WORKER DIAG] put=0.3s` → 写入队列本身不慢

3. **确认 Worker 慢在数据处理**
   - `[WORKER SLOW] task=2.5s, pio=0.2s` → task 远大于 pio，说明是计算密集
   - `[WORKER TASK DETAIL] ld_data_pipeline=2.3s` → 具体是 ld_data_pipeline 慢

4. **下钻到具体 transform**
   - `[LD_TRANSFORMS] augment=1.8s` → augment transform 慢
   - `[IO DETAIL] transform=augment time=1.8s` → 确认是 augment 这个 transform

#### 结论

**根因**：Worker 数据处理慢（具体是 augment transform 耗时 1.8s），生产速度跟不上消费速度，导致队列耗尽。

**证据链**：
```
队列耗尽 (EXHAUSTED=True)
  + Worker 忙碌 (fetch=2.5s, idle=0.1s)
  + Worker 数据处理慢 (task=2.5s >> pio=0.2s)
  + 具体 pipeline 慢 (ld_data_pipeline=2.3s)
  + 具体 transform 慢 (augment=1.8s)
  → 根因：augment transform 计算密集，Worker 生产不足
```

**优化方向**：
- 优化 augment transform 算法（向量化、缓存、并行）
- 减少不必要的增强操作
- 增加 worker 数（但需注意 CPU 竞争）
- 考虑预计算或使用更轻量级的增强策略

---

### 4.4 案例 B：训练计算慢导致队列饱和（主进程消费不及时）

#### 场景描述

训练过程中 `data_load` 很低（< 0.1s），但队列经常满，Worker 闲置等待，整体 step_time 偏高。

#### 日志证据

```
# 队列状态：满但不是空
[QUEUE_DEPTH] rank=0 step=100 qsize=20 capacity=20 usage_pct=100% EXHAUSTED=False
[QUEUE_DEPTH] rank=0 step=101 qsize=20 capacity=20 usage_pct=100% EXHAUSTED=False
[QUEUE_DEPTH] rank=0 step=102 qsize=19 capacity=20 usage_pct=95% EXHAUSTED=False

# 队列健康状态：正常（不饥饿）
[PREFETCH HEALTH] rank=0 epoch=1 health=OK starve_steps=0 exhausted_steps=0 total_steps=100

# 队列写入慢（因为队列满）
[QUEUE PUT SLOW] worker_pid=12345 blocked=1.2s qsize=20 capacity=20
[QUEUE PUT SLOW] worker_pid=12346 blocked=1.5s qsize=20 capacity=20

# 训练计算慢
[TRAIN_STEP_PROFILE] rank=0 step=100 preproc=0.05s forward=3.5s parse_loss=0.1s backward=4.2s opt_step=0.2s zero_grad=0.05s total=8.1s
[TRAIN_STEP_PROFILE] rank=0 step=101 preproc=0.05s forward=3.8s parse_loss=0.1s backward=4.5s opt_step=0.2s zero_grad=0.05s total=8.7s

# Step 分解：train 远大于 data_load
[STEP] rank=0 step=100 data_load=0.08s train=8.0s after=0.05s total=8.2s gpu_idle=0.0s
[STEP] rank=0 step=101 data_load=0.10s train=8.5s after=0.05s total=8.7s gpu_idle=0.0s

# Worker 状态：闲置等待（idle 高）
[WORKER DIAG] worker_pid=12345 fetch=0.3s idx_wait=0.1s idle=5.2s put=1.2s
[WORKER DIAG] worker_pid=12346 fetch=0.3s idx_wait=0.1s idle=5.5s put=1.5s
[WORKER DIAG] worker_pid=12347 fetch=0.3s idx_wait=0.2s idle=4.8s put=1.1s

# Forward 子模块耗时
[FORWARD_HOOK] rank=0 step=100 top5_modules: backbone=1.2s neck=0.5s head1=0.8s head2=0.7s head3=0.3s
```

#### 定界分析

**分析步骤**：

1. **确认队列满但不饥饿**
   - `[QUEUE_DEPTH] qsize=20, capacity=20` → 队列满
   - `[PREFETCH HEALTH] health=OK, starve_steps=0` → 队列不饥饿

2. **确认队列写入被阻塞**
   - `[QUEUE PUT SLOW] blocked=1.2s, qsize=20, capacity=20` → Worker 写入慢（因为队列满）

3. **确认训练计算慢**
   - `[TRAIN_STEP_PROFILE] forward=3.5s, backward=4.2s` → 训练计算慢
   - `[STEP] data_load=0.08s, train=8.0s` → train 远大于 data_load（100 倍）

4. **确认 Worker 闲置**
   - `[WORKER DIAG] fetch=0.3s, idle=5.2s` → Worker 数据处理快（fetch 低），但闲置等待（idle 高）
   - `[WORKER DIAG] put=1.2s` → 写入队列被阻塞（因为队列满）

5. **下钻到具体子模块**
   - `[FORWARD_HOOK] backbone=1.2s, head1=0.8s, head2=0.7s` → backbone 和 head 计算量大

#### 结论

**根因**：训练计算慢（forward=3.5s, backward=4.2s），主进程消费不及时，队列饱和后 Worker 被阻塞。

**证据链**：
```
队列满 (qsize=capacity=20)
  + 队列不饥饿 (health=OK, starve_steps=0)
  + 队列写入被阻塞 (QUEUE PUT SLOW blocked=1.2s)
  + 训练计算慢 (forward=3.5s, backward=4.2s, train=8.0s >> data_load=0.08s)
  + Worker 闲置等待 (idle=5.2s, fetch=0.3s)
  → 根因：训练计算慢，主进程消费不及时，队列饱和
```

**优化方向**：
- 优化 forward 计算（减少 backbone/head 计算量、使用更高效的算法）
- 优化 backward 计算（gradient accumulation、减少 allreduce 频率）
- 增大队列容量（prefetch_factor）吸收波动（但这只是缓解，不是根治）
- 考虑使用混合精度训练加速计算

---

### 4.5 案例 C：DDP Barrier 反向阻塞（特殊场景）

#### 场景描述

Worker 大量闲置，但队列有数据且健康。表面看像是数据侧问题，但实际是 DDP 通信导致的反向阻塞。

#### 日志证据

```
# 队列状态：有数据，不耗尽
[QUEUE_DEPTH] rank=0 step=100 qsize=10 capacity=20 usage_pct=50% EXHAUSTED=False
[QUEUE_DEPTH] rank=0 step=101 qsize=12 capacity=20 usage_pct=60% EXHAUSTED=False

# 队列健康状态：正常
[PREFETCH HEALTH] rank=0 epoch=1 health=OK starve_steps=0 exhausted_steps=0 total_steps=100

# Worker 状态：大量闲置
[WORKER DIAG] worker_pid=12345 fetch=0.3s idx_wait=0.1s idle=25.0s put=0.1s
[WORKER DIAG] worker_pid=12346 fetch=0.3s idx_wait=0.1s idle=28.0s put=0.1s
[WORKER DIAG] worker_pid=12347 fetch=0.3s idx_wait=0.2s idle=22.0s put=0.1s

# 跨 rank 不均衡
[CROSS-RANK SPIKE] rank=0 step=100 times=[15.2, 12.1, 8.5, 9.0, 10.2, 11.5, 8.8, 9.5] max=15.2 min=8.1 avg=10.6 ratio=1.88
[CROSS-RANK SPIKE] rank=0 step=101 times=[16.0, 12.5, 8.8, 9.2, 10.5, 11.8, 9.0, 9.8] max=16.0 min=8.5 avg=10.9 ratio=1.88

# Step 分解：train 高
[STEP] rank=0 step=100 data_load=0.1s train=15.0s after=0.1s total=15.3s gpu_idle=0.0s

# Backward 跨 rank 不均衡
[BACKWARD_BARRIER] rank=0 step=100 max=5.2s min=3.8s gap=1.4s straggler_rank=0
[BACKWARD_BARRIER] rank=0 step=101 max=5.5s min=4.0s gap=1.5s straggler_rank=0
```

#### 定界分析

**分析步骤**：

1. **确认队列有数据且健康**
   - `[QUEUE_DEPTH] qsize=10, capacity=20` → 队列有数据
   - `[PREFETCH HEALTH] health=OK` → 队列健康

2. **确认 Worker 大量闲置**
   - `[WORKER DIAG] idle=25.0s` → Worker 大量闲置
   - `[WORKER DIAG] fetch=0.3s` → Worker 数据处理快（不是数据处理慢）
   - `[WORKER DIAG] put=0.1s` → 写入队列快（不是队列背压）

3. **确认跨 rank 不均衡**
   - `[CROSS-RANK SPIKE] ratio=1.88` → 跨 rank 不均衡
   - `[BACKWARD_BARRIER] gap=1.4s, straggler_rank=0` → backward 有 straggler rank

4. **推断根因**
   - Worker 完成数据处理后等待主进程消费
   - 主进程被 DDP allreduce barrier 阻塞（等待其他 rank）
   - 这是 DDP 训练的固有现象，非数据侧问题

#### 结论

**根因**：DDP barrier 反向阻塞。Worker 完成数据处理后等待主进程消费，但主进程被 DDP allreduce barrier 阻塞。

**证据链**：
```
队列有数据且健康 (qsize=10, health=OK)
  + Worker 大量闲置 (idle=25.0s, fetch=0.3s)
  + 跨 rank 不均衡 (CROSS-RANK SPIKE ratio=1.88)
  + Backward 有 straggler (BACKWARD_BARRIER gap=1.4s, straggler_rank=0)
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

### 4.6 三种队列问题场景对比

| 场景 | 队列状态 | Worker 状态 | 训练计算 | 根因 | 优化方向 |
|------|---------|------------|---------|------|---------|
| **案例 A**: 队列写入不及 | `qsize=0, EXHAUSTED=True`<br>`health=STARVED` | `fetch 高, idle 低`<br>Worker 忙碌 | `data_load 高`<br>`train 正常` | Worker 数据处理慢，生产不足 | 优化 transform/ pipeline |
| **案例 B**: 训练计算慢导致队列饱和 | `qsize=capacity`<br>`health=OK` | `idle 高, fetch 低`<br>Worker 闲置 | `forward/backward 高`<br>`train >> data_load` | 训练计算慢，主进程消费不及时 | 优化 forward/backward |
| **案例 C**: DDP barrier 反向阻塞 | `qsize=正常`<br>`health=OK` | `idle 极高`<br>Worker 大量闲置 | `train 高`<br>`CROSS-RANK SPIKE ratio 高` | DDP allreduce 阻塞，主进程被其他 rank 拖慢 | 优化 backward/通信 |

---

### 4.7 定界要点总结

**关键原则**：

1. **队列耗尽 ≠ Worker 慢**
   - 队列耗尽可能是 Worker 生产不足（案例 A）
   - 也可能是训练计算慢导致队列饱和（案例 B）
   - 还可能是 DDP 通信阻塞（案例 C）

2. **Worker idle 高 ≠ 数据侧问题**
   - Worker idle 高可能是因为 DDP barrier 反向阻塞（案例 C）
   - 需要结合 `[CROSS-RANK SPIKE]` 和 `[BACKWARD_BARRIER]` 判断

3. **队列满 ≠ 队列健康**
   - 队列满（`qsize=capacity`）但 `health=OK` 说明是训练计算慢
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
