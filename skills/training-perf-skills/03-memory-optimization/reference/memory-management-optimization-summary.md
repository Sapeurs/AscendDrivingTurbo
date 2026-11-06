# 显存管理优化全过程总结

> 本文总结某多任务大模型在昇腾 NPU 平台上进行显存管理优化的完整过程，包括背景痛点、优化原理、
> 环境变量配置调优与各项显存优化方法（定期 empty_cache、主动销毁大的中间特征张量、
> 预创建 NPU device_zero、常量缓存）的实施细节与效果，并给出显存管理实践建议。

---

## 1. 背景与痛点

### 1.1 未优化时的核心问题

在显存管理未优化的情况下，存在以下三大痛点：

| 痛点                        | 具体表现                                                                                                        | 影响                               |
| --------------------------- | --------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **碎片化导致分配失败/变慢** | 虽然总显存看似充裕，但缺乏连续的大空闲块，导致每次大 Tensor 分配时都需要申请新的显存段（Segment），而非复用旧块 | 分配延迟增大，训练 step 耗时不稳定 |
| **多流未复用导致峰值过高**  | 不同 Stream（数据加载、前向、反向、通信）之间的显存无法共享，导致峰值显存占用远超实际需求                       | 进一步加剧碎片化压力，OOM 风险增加 |
| **GC 开销拖慢性能**         | 频繁的碎片整理和内存回收动作（Garbage Collection）占用了 CPU 时间，并阻塞了算子下发                             | Step 耗时从正常值攀升至 20s+       |

### 1.2 优化前基线性能

| 指标             | 数值      |
| ---------------- | --------- |
| 1 机单 step 耗时 | **7.5s**  |
| 8 机单 step 耗时 | **9.61s** |
| 8 机线性度       | **78%**   |

---

## 2. 优化原理

### 2.1 NPU 显存管理机制

昇腾 NPU 的显存管理与 GPU CUDA 类似，采用**段式分配（Segment-based Allocation）**：

```
显存分配流程：
  请求分配 Tensor → 查找空闲块 → 无合适块 → 申请新 Segment（2MB 起）
  → Segment 内切分 → 返回指针

碎片化问题：
  大量小 Tensor 频繁分配/释放 → Segment 内部产生空洞
  → 虽然总空闲显存充裕，但无连续大块 → 大 Tensor 分配失败或变慢
```

### 2.2 优化维度总览

| 维度               | 工具/参数                     | 作用                                |
| ------------------ | ----------------------------- | ----------------------------------- |
| **显存分配器调优** | `PYTORCH_NPU_ALLOC_CONF`      | 控制分片大小、扩展策略、GC 触发阈值 |
| **多流内存复用**   | `MULTI_STREAM_MEMORY_REUSE`   | 不同 Stream 共享显存段，降低峰值    |
| **显存占比控制**   | `PYTORCH_NPU_MEM_FRACTION`    | 限制进程可用显存比例，防止 OOM      |
| **碎片主动清理**   | `torch_npu.npu.empty_cache()` | 定期释放未使用的缓存段，回收碎片    |
| **中间特征张量销毁** | `del` / `gc.collect()`      | 主动销毁不再使用的中间特征张量引用，释放 NPU 显存 |
| **预创建 device_zero** | `torch.tensor(0.0).npu()` | 常驻零张量对齐设备比较，设备端布尔比较替代 torch.where |
| **常量缓存**       | `register_buffer` 常驻        | 常量张量一次创建驻留 NPU，避免每步重建 |

---

## 3. 优化过程

### 3.1 PYTORCH_NPU_ALLOC_CONF（显存分配器）

通过环境变量控制 NPU 显存分配行为，包含三个关键子参数：

| 参数                           | 最终值    | 含义                           | 调优分析                                                     |
| ------------------------------ | --------- | ------------------------------ | ------------------------------------------------------------ |
| `expandable_segments`          | **False** | 可扩展段内存分配策略           | 开启后段可动态扩展，但在本模型中反而加剧碎片化，关闭后更稳定 |
| `max_split_size_mb`            | **256**   | 限制单次内存分片最大大小（MB） | 控制单块通信桶最大占用显存，避免过大分片导致碎片             |
| `garbage_collection_threshold` | **0.8**   | 显存使用率达到该阈值时触发 GC  | 80% 时主动回收，避免被动触发导致训练阻塞                     |

**最终配置**：

```bash
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"
```

### 3.2 MULTI_STREAM_MEMORY_REUSE（多流内存复用）

| 参数                        | 最终值 | 含义               | 效果                                             |
| --------------------------- | ------ | ------------------ | ------------------------------------------------ |
| `MULTI_STREAM_MEMORY_REUSE` | **1**  | 开启多流间内存复用 | 不同 Stream 可共享已分配的显存段，减少总显存占用 |

```bash
export MULTI_STREAM_MEMORY_REUSE=1
```

**原理**：默认情况下，数据加载 Stream、前向计算 Stream、反向计算 Stream、通信 Stream 各自独立分配显存。开启复用后，一个 Stream 释放的显存段可被其他 Stream 复用，显著降低峰值显存。

### 3.3 PYTORCH_NPU_MEM_FRACTION（显存占比控制）

| 参数                       | 最终值 | 含义                         | 调优过程                                                                      |
| -------------------------- | ------ | ---------------------------- | ----------------------------------------------------------------------------- |
| `PYTORCH_NPU_MEM_FRACTION` | *0.85* | 限制每个进程可使用的显存比例 | 0.9 时显存未完全控制住（58.5G）；0.85 后显存「很固定」；最终使用 0.9 且无 OOM |

```bash
export PYTORCH_NPU_MEM_FRACTION=0.85
# 或代码中：torch.npu.set_per_process_memory_fraction(0.85)
```

### 3.4 empty_cache（显存碎片主动清理）

| 参数/操作                     | 最终值           | 含义                                           |
| ----------------------------- | ---------------- | ---------------------------------------------- |
| `torch_npu.npu.empty_cache()` | **每 50 步一次** | 主动释放显存缓存，清理碎片，回收未使用的显存段 |

```python
# 模型初始化后、第一步前调用一次（缓解初始碎片）
torch_npu.npu.empty_cache()

# 训练循环中定期调用（每 50 步或 20 步）
if step % 50 == 0:
    torch_npu.npu.empty_cache()
```

**调优实验对比**：

| 频率      | 效果                                  | 副作用                                                            |
| --------- | ------------------------------------- | ----------------------------------------------------------------- |
| 不调用    | 100 步后多数 step 耗时 6~8s，波动明显 | —                                                                |
| 50 步一次 | 波动基本消除，超过 6.5s 的 step 偏少  | 较小                                                              |
| 20 步一次 | 性能更快，active 显存下降约 1G        | empty_cache 本身耗时被计入 data_time，导致 data_time 一步长一步短 |

**关键发现**：通过 profiling 实锤确认 empty_cache 的耗时会被计入 `data_time` 统计，因此 **50 步是更优平衡点**。

### 3.5 主动销毁大的中间特征张量（释放 NPU 显存）

**背景与症状**：显存占用随 step 单调增长（只增不减），最终 OOM。根因是大的中间特征张量被 Python 侧长期持有：

| 持有方式           | 典型场景                                         |
| ------------------ | ------------------------------------------------ |
| 列表/字典累积      | 每步把特征图 append 到 list 做可视化/调试/统计   |
| 闭包/全局变量      | 中间结果被缓存到全局 dict，跨 step 存活          |
| 异常分支未清理     | try/except 或条件分支中提前返回，引用未释放      |
| 梯度 buffer 保留   | `zero_grad()` 未用 `set_to_none=True`，旧梯度常驻 |

**原理**：NPU 显存释放链路为 `Tensor 引用 → Python 引用计数归零 → 归还 PyTorch NPU 分配器缓存 → empty_cache 归还底层`。`del` 只做第一步（断引用），显存先进入分配器缓存被后续分配复用；配合定期 `empty_cache()`（§3.4）才真正归还底层。

**实施代码**：

```python
# 1. 大特征图/中间结果不再使用时，主动删除引用
for feat in large_features:
    del feat
del large_features

# 2. 兜底触发 Python GC，释放循环引用对象
import gc
gc.collect()

# 3. 梯度置空使用 set_to_none=True（避免保留旧梯度 buffer）
optimizer.zero_grad(set_to_none=True)

# 4. 反例：调试代码不要在训练循环中累积中间结果
# ❌ debug_feats.append(feats[-1])   # 每步持有 1 份大特征图
```

**排查方法**：

1. 日志 memory 字段或 `npu-smi info` 确认显存只增不减
2. 使用显存 snapshot（pickle）+ `torch_npu.npu.memory_allocated()/max_memory_allocated()` 定位增量来源
3. 代码审查：重点检查训练循环内的 list/dict append、全局缓存、调试钩子
4. 修复验证：`del` + `gc.collect()` 后显存曲线应回落平稳

### 3.6 预创建 NPU 上的 device_zero（设备端布尔比较替代 torch.where）

**背景与痛点**：训练循环中存在无效值/零值判断场景（如深度图有效性判断、掩码生成、无效索引筛选）。原始写法使用 `torch.where` 做逐元素选择或取索引，该算子在昇腾上为低效算子路径，开销更高；且比较操作数（标量 0）与数据不在同一设备侧对齐。

**原理**：在初始化阶段预创建常驻 NPU 的零张量 `device_zero = torch.tensor(0.0).npu()`，供后续**对齐设备比较**使用；训练循环中用设备端布尔比较（`x <= device_zero`）直接产出布尔掩码，替代 `torch.where`，减少昇腾低效算子调用。

**实施代码**：

```python
# 初始化阶段预创建一次（真实项目写法）
if IS_NPU_AVAILABLE:
    self.device_zero = torch.tensor(0.0).npu()

# 训练循环中
# ❌ 反例：torch.where 逐元素选择/取索引，昇腾上为低效算子路径
# invalid_index = torch.where(depth_input <= 0)

# ✅ 正例：设备端布尔比较，直接产出布尔掩码
invalid_index = depth_input <= self.device_zero
depth_input = depth_input.masked_fill(invalid_index, -1.0)   # 或按业务使用掩码
```

**注意事项**：

- device_zero 值恒为 0，禁止原地写（`fill_`/`copy_` 写入会污染所有使用点）
- dtype 需与参与比较的张量一致（float32/float16 场景各建一份）
- 比较结果为布尔掩码，后续按业务消费（masked_fill / 逻辑运算等）
- 涉及动态 shape 的 `zeros_like`/`full_like` 无法用固定 device_zero 替代，属正常按需分配

### 3.7 常量缓存（常量张量一次性驻留 NPU）

**适用对象**（每步值不变、反复使用的张量）：

| 类型                 | 示例                                            |
| -------------------- | ----------------------------------------------- |
| 注意力掩码           | attention mask、causal mask、key padding mask   |
| 位置信息             | position embedding、position_ids、arange 序列   |
| 结构性缓存           | RoPE 缓存、网格坐标、固定索引表                 |
| 标量/形状常量        | 归一化系数、固定 scale、固定 shape 的常量张量   |

**原理**：在模型 `__init__` 或首次前向时创建一次并驻留 NPU，注册为 `register_buffer(..., persistent=False)`（不随 checkpoint 保存、随 `.npu()`/`.to()` 自动迁移设备）。每步直接复用，消除重复的分配 + 计算 + H2D 拷贝，降低显存频繁申请/释放（churn）带来的碎片。

**实施代码**：

```python
class MyModel(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # 常量一次性创建，persistent=False 不写入 checkpoint
        self.register_buffer('attn_mask_const', self.build_attn_mask(), persistent=False)

    def forward(self, x):
        attn_mask = self.attn_mask_const   # 每步直接复用
        ...
```

动态 shape 场景（如变长序列训练）需按 shape/dtype 缓存：

```python
_mask_cache = {}

def get_cached_mask(seq_len, dtype, device):
    key = (seq_len, dtype)
    if key not in _mask_cache:
        _mask_cache[key] = torch.triu(
            torch.ones(seq_len, seq_len, dtype=dtype, device=device), diagonal=1)
    return _mask_cache[key]
```

**注意事项**：

- 缓存 key 必须包含 shape 和 dtype，避免动态 shape 下错误复用
- 缓存字典常驻显存，需评估总量（多档 shape 场景），必要时加 LRU 淘汰
- `persistent=False` 避免常量写入 checkpoint 导致权重文件膨胀
- 常量张量在 DDP 下各 rank 独立创建即可（值确定，无需广播）

---

## 4. 优化效果

### 4.1 性能数据对比

下表示了显存管理优化前后的性能对比：

| 指标           | 优化前 | 优化后    | 收益       |
| -------------- | ------ | --------- | ---------- |
| 1 机 step 耗时 | 7.5s   | **6.92s** | **↓7.7%** |
| 8 机 step 耗时 | 9.61s  | **8.69s** | **↓9.5%** |
| 8 机线性度     | 78%    | **79.6%** | +1.6pp     |

### 4.2 关键改善

- **性能提升**：单机与多机的性能均有 7% 以上的提升
- **耗时尖峰缓解**：8 机波动峰值控制在 11s 以内
- **总显存固定**：总显存得到有效控制，降到 50GB 以内

### 4.3 效果汇总

| 指标             | 优化前                                    | 优化后                                      |
| ---------------- | ----------------------------------------- | ------------------------------------------- |
| 100 步后性能劣化 | 越跑越慢，6~8s/step                       | 通过 empty_cache 基本消除                   |
| 显存碎片         | stream 中显存很空但触发 2MB segment-alloc | 通过 empty_cache + expandable_segments 缓解 |
| 显存占用稳定性   | 波动                                      | PYTORCH_NPU_MEM_FRACTION=0.85 后「很固定」  |

---

## 5. 显存管理实践建议

### 5.1 通用建议

| 建议                         | 说明                                                     |
| ---------------------------- | -------------------------------------------------------- |
| **定期 empty_cache**         | 建议每 50 步调用一次，平衡碎片清理与额外开销             |
| **主动销毁中间特征张量**     | 显存只增不减时排查跨 step 引用，`del` + `gc.collect()` 释放，配合定期 empty_cache 归还底层 |
| **预创建 device_zero**       | 预创建常驻零张量（`torch.tensor(0.0).npu()`），配合设备端布尔比较替代 torch.where |
| **常量缓存**                 | mask/position 等常量张量 `register_buffer(persistent=False)` 一次性驻留 NPU |
| **控制 max_split_size_mb**   | 根据模型最大 Tensor 大小设置，避免过大分片               |
| **开启多流内存复用**         | `MULTI_STREAM_MEMORY_REUSE=1` 几乎无副作用，建议默认开启 |
| **显存占比留余量**           | 设为 0.85~0.9，留出 10~15% 给系统和通信缓冲              |
| **关闭 expandable_segments** | 在碎片化严重的场景下，关闭可扩展段反而更稳定             |

### 5.2 完整环境变量配置

```bash
# 显存分配器
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"

# 多流内存复用
export MULTI_STREAM_MEMORY_REUSE=1

# 显存占比控制
export PYTORCH_NPU_MEM_FRACTION=0.85
```

### 5.3 调优流程建议

```
1. 使用显存 snapshot（pickle）分析当前显存分配详情和碎片情况
2. 确认峰值显存占用，设置 PYTORCH_NPU_MEM_FRACTION 留 10~15% 余量
3. 开启 MULTI_STREAM_MEMORY_REUSE=1
4. 调整 max_split_size_mb（从模型最大 Tensor 大小出发）
5. 在训练循环中加入 empty_cache（从 50 步开始，逐步调优）
6. 排查训练循环内跨 step 持有的中间张量引用（显存只增不减时），用 del + gc 修复
7. 检查循环内的 torch.where 无效值判断，改为预创建 device_zero + 设备端布尔比较；常量张量改为常量缓存
8. 通过 profiling 验证 empty_cache 耗时是否被计入 data_time
9. 对比 expandable_segments=True/False 的效果
```

### 5.4 注意事项

- **empty_cache 频率不宜过高**：20 步一次虽然清理更彻底，但其耗时会被计入 data_time，导致 data_time 出现交替波动
- **del 只断开引用**：显存先归还分配器复用，需配合定期 empty_cache 才归还底层，两者组合使用
- **device_zero 禁止原地修改**：值恒为 0 的常驻比较操作数；dtype 与参与比较的张量一致，比较结果（布尔掩码）按业务消费
- **常量缓存防错误复用**：动态 shape 场景按 shape/dtype 建缓存字典；buffer 用 persistent=False 避免污染 checkpoint
- **profiling 确认**：通过 profiling 实锤确认 empty_cache 的耗时被计入 `data_time` 统计
- **不同模型显存特征不同**：建议先做显存 snapshot 分析，了解碎片分布后再针对性调优
- **多机场景更敏感**：显存碎片化在多机训练中会放大，因为通信 buffer 也需要连续显存

### 5.5 显存优化方法的组合关系

```
主动销毁中间张量（del 释放引用）─┐
                                 ├──> 分配器缓存可复用 ──> empty_cache 归还底层、清碎片（§3.4）
预创建 device_zero ──────────────┤
常量缓存 ─────────────────────────┘
```

- **device_zero**（布尔比较替代 torch.where）与**常量缓存**从源头减少低效算子与重复分配；**主动销毁中间张量**保证不再使用的显存及时可回收；**empty_cache** 兜底归还底层
- 推荐注入顺序：先常量缓存、device_zero（无副作用、收益稳定），再中间张量主动销毁（需逐处排查），最后调 empty_cache 频率
- 效果验证统一走 Skill 07「step数据对比工具」：注入前后各训 200 步，对比 step 11~200 均值的 time/memory 指标
