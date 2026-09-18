# 参考文档索引 & 历史案例库

> 本文件为 L3 资源层索引，记录历史分析案例（001-017 号文档）的关键经验。
> 仅在需要参考历史案例时加载，避免占用上下文窗口。

---

## 一、文档总览

| 编号 | 标题 | 日期 | 核心内容 | 关键经验 |
|------|------|------|----------|----------|
| 001 | 30步周期性train_total波动根因分析 | 0810 | 提出 SOAP precondition 30步周期假设；设计第一轮日志方案 | 假设驱动的分析方法：先假设→加日志验证→推翻/确认 |
| 002 | onemodel训练每30步周期性冲高根因分析 | 0810 | 进一步验证 SOAP 假设，扩展分析范围 | 周期性冲高不一定来自优化器 |
| 003 | 8机128die周期性冲高根因分析 | 0810 | 多机场景下的冲高分析 | 多机 vs 单机对比是有效的定界手段 |
| **004** | **P0日志加插修改明细** | **0810** | **第一轮日志注入的完整代码 diff** | **monkey-patch 模式、采样步控制、rank 0 打印** |
| 005 | 8机vs1机baseline耗时差异分析 | 0810 | 8机比1机慢 +2.9s 的初步分析 | forward 差异 +0.7s，backward 差异 +1.7s |
| 006 | 1机AdamW训练冲高根因分析 | 0810 | **推翻 SOAP 假设**：AdamW 也有冲高 | 假设推翻是正常流程，不浪费 |
| **007** | **第二轮加插日志方案** | **0810** | **6 个新日志标签的设计与实现** | **forward_hook、comm_hook、grad_norm、backward_split** |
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
| **017** | **001-016综合总结** | **0811** | **16 篇文档的综合总结** | **8 次假设推翻、3 大核心问题、唯一有效路径** |
| **38** | **训练日志关键标签字段说明手册** | **-** | **所有 DEBUG 日志标签的完整说明** | **字段含义、触发条件、诊断技巧** |
| **39** | **训练性能瓶颈快速定界指南** | **-** | **性能定界决策树** | **5 层下钻、8 个必看日志、5 种结论模板** |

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

## 四、文件路径索引

| 文件 | 涉及的日志标签 |
|------|----------------|
| `engine/loops/train_loop.py` | STEP, CROSS-RANK SPIKE, SBN SLOW, QUEUE PUT/GET SLOW, DL GET_DATA BLOCKED, DL NEXT_DATA, QUEUE STATE, QUEUE TREND, PREFETCH HEALTH, QUEUE_DEPTH, EPOCH QUEUE SUMMARY |
| `models/wrapper/distributed.py` | TRAIN_STEP_PROFILE, MOD_DIAG, GRAD_NORM, BACKWARD_SPLIT, BACKWARD_BARRIER, FORWARD_HOOK, DDP_BUCKET |
| `datasets/main_dataset/dataset.py` | WORKER SLOW, WORKER TASK DETAIL, WORKER DATA INFO, IO DETAIL, LD_TRANSFORMS |
| `qr_npu_plugin/bind_core_opt/fetch.py` | FETCH BATCH, FETCH SAMPLE SLOW, FETCH COLLATE SLOW |
| `qr_npu_plugin/bind_core_opt/worker.py` | WORKER DIAG, WORKER SUMMARY |
| `datasets/main_dataset/road_geometry_utils.py` | PARSE_LABEL, PARSE_INFO, FILTER_PROCESS_DETAIL, CENTERLINE_PROF, FIX_INTERSECTION_PROF |
| `models/heads/road_geometry_head.py` | MARKING_LOSS_TIMER |
| `project/models/detectors/perception_onemodel/perception_onemodel.py` | FORWARD_TASK, FORWARD_CROSS_ATTN, TRAIN_STEP_PROFILE |
| `project/engine/optim/road_geometry/soap.py` | SOAP_PROFILE |
