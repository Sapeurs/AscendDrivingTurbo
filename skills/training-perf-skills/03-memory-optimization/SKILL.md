---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: memory-optimize
description: >
  显存优化 Skill。通过调整显存管理参数（PYTORCH_NPU_ALLOC_CONF、MULTI_STREAM_MEMORY_REUSE、
  TASK_QUEUE_ENABLE、PYTORCH_NPU_MEM_FRACTION、empty_cache 等），
  优化昇腾 NPU 分布式训练的显存利用率和碎片问题，集成 Skill 07 生成对比报告。
  
  **适用范围**: 仅针对昇腾 NPU 训练优化，不适用于 GPU 训练。
  所有性能优化 Skill 均基于 NPU 环境设计和验证。
  
  **注意**: DDP 参数验证（bucket_cap_mb、static_graph、gradient_as_bucket_view）已迁移至 Skill 04「通信优化」。

  当用户提出"显存优化"、"显存碎片"、"PYTORCH_NPU_ALLOC_CONF"
  或提及"memory-optimize"时，使用当前 skill。
version: 1.0.0
keywords:
  - 显存优化
  - 显存碎片
  - PYTORCH_NPU_ALLOC_CONF
  - MULTI_STREAM_MEMORY_REUSE
  - TASK_QUEUE_ENABLE
  - PYTORCH_NPU_MEM_FRACTION
  - empty_cache
  - memory-optimize
triggers:
  - 显存优化
  - 显存碎片
  - PYTORCH_NPU_ALLOC_CONF
  - MULTI_STREAM_MEMORY_REUSE
  - empty_cache
  - memory-optimize
  - memory optimization
  - VRAM optimization
  - GPU memory
  - memory fragmentation
metadata:
  author: user
  category: optimization
  depends_on:
    - skill-07  # step 数据对比（日志解析 + Excel 报表）
    - skill-06  # 训练 DEBUG 日志框架（可选，用于定位显存瓶颈）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---
# 显存优化


## 多 Agent 兼容

本 Skill 支持多种 AI 编码 Agent 导入使用。通过 `workdir/skill/convert_skills.py` 自动生成适配格式：

| Agent | 格式 | 路径 | 状态 |
|-------|------|------|------|
| Claude Code / OpenCode | SKILL.md | `.claude/skills/<name>/SKILL.md` | ✅ 原生 |
| Cursor | .mdc | `.cursor/rules/<name>.mdc` | ✅ 已适配 |
| OpenAI Codex | AGENTS.md | `AGENTS.md` | ✅ 已适配 |
| Cline / Roo Code | .clinerules | `.clinerules/<name>.md` | ✅ 已适配 |

> **重新生成**: `python workdir/skill/convert_skills.py`
> **清除生成**: `python workdir/skill/convert_skills.py --clean`

---

## ⚠️ 质量保障（强制执行）

### 禁止提前输出部分报告

**绝对禁止以下行为：**
- ❌ 在实验未全部完成时生成"部分报告"
- ❌ 在实验未全部完成时输出"初步结论"
- ❌ 使用"实验进行中"等模糊表述来掩盖未完成状态
- ❌ 为了快速输出而跳过必要的实验步骤

**正确做法：**
- ✅ 严格按照验证方案，完成所有轮次（Round）的所有实验
- ✅ 所有实验完成后，统一生成完整报告
- ✅ 如果某个实验被跳过（如 OOM、硬件不支持），必须明确说明原因并记录
- ✅ 报告必须基于完整的实验数据，不允许"部分数据 + 推测"

### 实验完成检查点

在每轮（Round）实验完成后，必须确认以下条件全部满足才能进入下一轮：

```markdown
□ 本轮所有方案都已执行完成
□ 所有日志文件已生成且完整（step 数 >= 目标步数）
□ 已从日志中提取关键指标（平均 time/data_time/memory）
□ 已记录本轮结论
□ 已更新任务状态追踪表（见下方）
```

**只有所有检查项都满足，才能进入下一轮。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| 轮次 | 方案 | 状态 | 完成度 | 关键指标 | 备注 |
|------|------|------|--------|---------|------|
| Round 1 | 基线训练 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | — |
| Round 1 | 优化环境变量 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | — |
| Round 2 | 显存管理参数优化 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | — |
| 综合报告 | — | ❌/⏳/✅ | 0-100% | — | 需等待所有实验完成 |
```

**规则：**
1. 每次执行一个方案后，必须更新状态表
2. 在生成报告前，必须检查状态表，确认所有方案都已完成
3. 如果有方案未完成，必须继续执行，不能生成报告

### 报告生成前置条件

**在生成任何报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Round 1 已完成 | □ | 所有方案都已执行，数据已提取 |
| Round 2 已完成 | □ | 所有方案都已执行，数据已提取 |
| 所有实验数据已汇总 | □ | 对比表格已填写完整 |
| 最优配置已确定 | □ | 基于完整数据得出结论 |

**如果任何一项未满足：**
- ❌ **禁止生成报告**
- ❌ **禁止输出"部分报告"或"初步结论"**
- ✅ **必须回到未完成的实验继续执行**

**违反此规则的后果：**
- 报告结论不可靠
- 可能导致选择次优配置
- 用户可能基于错误结论做出决策

---

## 定位

> 通过系统性调整显存管理参数，优化昇腾 NPU 分布式训练的显存利用率和碎片问题。
>
> **定位**: 扩展 Skill，基于 Skill 06「训练DEBUG日志框架」的性能分析能力，集成 Skill 07「step数据对比工具」生成量化对比报告。
>
> **架构说明**: 本 Skill 是原子 Skill 之一。所有原子 Skill 开发完成后，
> 将汇总为端到端的「训练调优」Skill，一键完成日志注入 → 绑核优化 → 显存优化 → 效果对比全流程。

> **⚠️ 重要说明：DDP 参数验证已迁移**
>
> DDP 相关参数验证（bucket_cap_mb、static_graph、gradient_as_bucket_view）已迁移至 **Skill 04「通信优化」**。
> 本 Skill 现在专注于显存管理参数优化：
> - `PYTORCH_NPU_ALLOC_CONF` — 显存分配器配置
> - `MULTI_STREAM_MEMORY_REUSE` — 多流内存复用
> - `TASK_QUEUE_ENABLE` — 任务队列优化
> - `PYTORCH_NPU_MEM_FRACTION` — 显存占比控制
> - `empty_cache` 频率优化
>
> 如需 DDP 参数调优，请参阅 Skill 04「通信优化」。

## 触发条件

当用户请求中包含以下关键词时激活本 skill：

- "显存优化"、"显存碎片"、"memory-optimize"
- "PYTORCH_NPU_ALLOC_CONF"、"MULTI_STREAM_MEMORY_REUSE"
- "显存管理"、"empty_cache"

## 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」
  └─ 提供 DEBUG 日志注入和性能分析能力
  └─ Phase 4 效果评估中提供日志解析基础

Skill 07「step数据对比工具」
  └─ Phase 3 效果评估中调用本 Skill 生成 Excel 对比报表
  └─ 提取 step 11~200 均值，用于量化优化效果
  └─ 本 Skill 将 Excel 路径附在分析报告中

Skill 01「CPU绑核」(可选前置)
  └─ 建议先完成 CPU 绑核优化，再进行显存优化
  └─ 两者独立，不做强制依赖

Skill 04「通信优化」(协同)
  └─ DDP 参数验证（bucket_cap_mb、static_graph）已迁移至 Skill 04
  └─ HCCL_BUFFSIZE 会影响显存占用，需协调调整
  └─ 建议先完成通信优化，再进行显存优化
```

## 所需输入

| 参数           | 必填 | 说明                                             |
| -------------- | ---- | ------------------------------------------------ |
| `config_file`  | 是   | 训练配置文件路径                                 |
| `npu_count`    | 是   | 每节点 NPU 数量                                  |
| `train_steps`  | 否   | 训练步数，默认 200                               |
| `ssh_info`     | 否   | SSH 连接信息（远程训练时需要）                   |
| `code_path`    | 否   | 远程机器上的代码路径（远程训练时需要）           |
| `log_path`     | 否   | 训练日志路径（远程训练时需要）                   |

## 工作流

### Phase 1: 环境探测

#### 1.1 检测训练框架和硬件

```bash
# 检测 NPU 类型
npu-smi info -l 2>/dev/null | head -10

# 检测 HCCL 版本
python -c "import torch_npu; print(torch_npu.__version__)" 2>/dev/null

# 检测当前显存配置
env | grep -i PYTORCH_NPU
env | grep -i MULTI_STREAM
```

#### 1.2 检测当前性能基线

如果已有训练日志，使用 Skill 07 分析当前基线性能：

```bash
python ${SKILL07_DIR}/scripts/parse_training_log.py <baseline_log> <baseline_log> -o baseline.xlsx
```

### Phase 2: 显存优化配置

#### 2.1 DDP 参数验证（已迁移）

> **DDP 参数验证（bucket_cap_mb、static_graph、gradient_as_bucket_view）已迁移至 Skill 04「通信优化」，本 Skill 不再包含 DDP 参数验证。**
>
> 如需 DDP 参数调优，请参阅 Skill 04「通信优化」中的「实验四：DDP 配置验证」。

#### 2.2 显存管理层面优化

**显存分配器配置**:

```bash
# 显存分配器（关键参数）
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"

# 多流内存复用（几乎无副作用，建议默认开启）
export MULTI_STREAM_MEMORY_REUSE=1

# 任务队列优化
export TASK_QUEUE_ENABLE=2

# 显存占比控制（留 15% 余量）
export PYTORCH_NPU_MEM_FRACTION=0.85
```

**empty_cache 频率优化**（需在代码中注入）:

```python
# 在训练循环中添加（每 50 步一次）
if step % 50 == 0:
    torch_npu.npu.empty_cache()
```

> 注意: empty_cache 的耗时会被计入 data_time，50 步是平衡点。详见 reference/memory-management-optimization-summary.md。

#### 2.3 显存优化执行步骤

1. **按显存管理参数配置环境变量**
2. **每组配置训练 200 步，取回日志**
3. **使用 Skill 07 生成对比 Excel**
4. **提取 step 11~200 均值**
5. **确定最优显存管理参数组合**

### Phase 3: 效果评估

#### 3.1 显存优化效果评估

使用 Skill 07 对比显存管理参数优化前后的性能：

```bash
# 对比基线 vs 显存管理参数优化
python ${SKILL07_DIR}/scripts/parse_training_log.py <baseline_log> <log_mem_opt> -o compare_mem.xlsx
```

**评估指标**:

| 指标 | 说明 |
|------|------|
| 平均 step 耗时 | step 11~200 均值 |
| 平均 memory | 显存占用均值 |
| 显存峰值 | 最大显存占用 |
| 显存碎片率 | 通过 empty_cache 前后对比评估 |

#### 3.2 生成汇总报告

使用模板生成显存优化的汇总报告（见 templates/memory_report.py）。

### Phase 4: 迭代优化

#### 4.1 基于结果调整

根据 Phase 3 评估结果，决定下一步优化方向：

| 现象 | 调整方向 |
|------|----------|
| 显存碎片严重 | 调整 max_split_size_mb 或 empty_cache 频率 |
| OOM 风险 | 降低 PYTORCH_NPU_MEM_FRACTION |
| 耗时波动大 | 调整 empty_cache 频率（20/50/100 步） |
| 显存占用过高 | 调整 garbage_collection_threshold |

#### 4.2 输出最终推荐配置

综合显存优化结果，输出最优配置组合：

```bash
# 显存配置
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"
export MULTI_STREAM_MEMORY_REUSE=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_MEM_FRACTION=0.85
```

## 训练执行

### SSH 远程训练

如果训练在远程机器执行，使用 SSH 方式：

```bash
# 1. 连接远程机器
ssh {user}@{host}

# 2. 进入代码目录
cd {code_path}

# 3. 设置环境变量（显存优化）
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"
export MULTI_STREAM_MEMORY_REUSE=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_MEM_FRACTION=0.85

# 4. 启动训练（200 步，nohup 后台运行）
nohup bash tools/dist_train.sh {config_file} {npu_count} --work-dir {work_dir} > train.log 2>&1 &
TRAIN_PID=$!
echo "训练已启动，PID: $TRAIN_PID"

# 5. 轮询监控训练进度
while true; do
    CURRENT_STEPS=$(grep "\[STEP\]" train.log | wc -l)
    echo "当前步数: $CURRENT_STEPS / 200"
    
    # 达到目标步数后，执行健壮进程清理（⚠️ 关键）
    if [ "$CURRENT_STEPS" -ge 200 ]; then
        echo "达到目标步数，执行健壮清理..."
        # 杀死所有相关进程（SIGKILL）
        pkill -9 -f "dist_train" 2>/dev/null
        pkill -9 -f "torchrun" 2>/dev/null
        pkill -9 -f "python.*train" 2>/dev/null
        sleep 5
        # 验证进程已死亡
        REMAINING=$(pgrep -f "dist_train|torchrun" 2>/dev/null | wc -l)
        [ "$REMAINING" -gt 0 ] && pgrep -f "dist_train|torchrun" | xargs kill -9 2>/dev/null
        # 等待端口释放
        for i in $(seq 1 10); do
            ss -tlnp 2>/dev/null | grep -q ':29501 ' || { echo "✅ 端口已释放"; break; }
            echo "⏳ 等待端口释放... ($i/10)" && sleep 3
        done
        break
    fi
    
    # 检查异常（OOM、loss 爆炸、训练卡住）
    if grep -qi "OutOfMemory\|CUDA out of memory" train.log; then
        echo "检测到 OOM，执行健壮清理..."
        pkill -9 -f "dist_train" 2>/dev/null
        pkill -9 -f "torchrun" 2>/dev/null
        break
    fi
    
    sleep 30  # 每 30 秒检查一次
done

# 6. 取回日志到本地
scp {user}@{host}:{log_path} ./local_log.txt
```

> **⚠️ 健壮进程清理**: 每次训练终止后必须执行完整的进程清理流程（杀全部 + 验证 + 等待端口释放），
> 详见 Skill 01 §3.4「健壮进程清理流程」。简单的 `kill` 只杀父进程，worker 变成孤儿进程
> 继续持有端口，导致下一次训练启动报 `port 29501 already in use`。

### 日志分析

取回日志后，使用 Skill 07 生成对比 Excel：

```bash
python ${SKILL07_DIR}/scripts/parse_training_log.py <log1> <log2> -o output.xlsx -skip 10 -max 200
```

提取 step 11~200 的均值用于对比。

## 验证方案

### 显存优化验证方案

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 基线训练（默认显存配置），200 步 | 基线性能，日志文件 log_baseline |
| 2 | 设置显存管理参数（PYTORCH_NPU_ALLOC_CONF 等） | 优化显存利用 |
| 3 | 训练 200 步，取回日志 | 日志文件 log_mem_opt |
| 4 | 使用 Skill 07 对比 log_baseline vs log_mem_opt | 评估显存管理效果 |
| 5 | 生成显存优化对比报告 | 报告文件 |

## L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 显存优化汇总报告模板 | `templates/memory_report.py` | ✅ 已有 | Phase 3 生成汇总报告时 |
| 显存管理优化全过程总结 | `reference/memory-management-optimization-summary.md` | ✅ 已有 | Phase 2 配置显存参数时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/log_analysis_skill/` | ✅ 已有 | Phase 3 生成对比 Excel 时 |
| **Skill 06** | `skill/06-training-debug-log-framework/` | ✅ 已有 | Phase 1 性能分析时 |

## 注意事项

- **empty_cache 频率**: 不宜过高（20 步会导致 data_time 波动），50 步是平衡点
- **显存占比预留**: PYTORCH_NPU_MEM_FRACTION 建议 0.85，留 15% 给系统和通信缓冲
- **garbage_collection_threshold**: 控制显存回收阈值，过低会增加 GC 开销
- **expandable_segments**: 在 NPU 上建议关闭（False），避免内存碎片
- **DDP 参数验证**: bucket_cap_mb、static_graph 等 DDP 参数已迁移至 Skill 04「通信优化」

## 示例调用

用户输入：

> 帮我优化显存配置

执行：

1. Phase 1: 环境探测，检测当前显存配置和性能基线
2. Phase 2 显存优化:
   - 基线训练（1 组 × 200 步）
   - 显存管理参数优化（1 组 × 200 步）
3. Phase 3: 使用 Skill 07 生成对比 Excel，评估效果
4. Phase 4: 输出最优配置组合和汇总报告

**总训练量**: 2 组 × 200 步 = 400 步
