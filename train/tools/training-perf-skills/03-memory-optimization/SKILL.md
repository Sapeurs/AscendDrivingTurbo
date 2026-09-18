---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: memory-optimize
description: >
  显存优化 Skill。通过调整显存管理参数（bucket_cap_mb、static_graph、PYTORCH_NPU_ALLOC_CONF 等），
  优化昇腾 NPU 分布式训练的显存利用率和 DDP 梯度同步效率，集成 Skill 07 生成对比报告。
  当用户提出"显存优化"、"bucket_cap_mb 调优"、"static_graph 配置"
  或提及"memory-optimize"时，使用当前 skill。
version: 1.0.0
keywords:
  - 显存优化
  - bucket_cap_mb
  - static_graph
  - 显存碎片
  - DDP 优化
  - PYTORCH_NPU_ALLOC_CONF
  - gradient_as_bucket_view
  - memory-optimize
triggers:
  - 显存优化
  - bucket_cap_mb 调优
  - static_graph 配置
  - 显存碎片
  - memory-optimize
  - memory optimization
  - VRAM optimization
  - GPU memory
  - memory fragmentation
  - bucket tuning
  - DDP memory
  - static graph
  - empty_cache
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

## 定位

> 通过系统性调整显存管理参数，优化昇腾 NPU 分布式训练的显存利用率和 DDP 梯度同步效率。
>
> **定位**: 扩展 Skill，基于 Skill 06「训练DEBUG日志框架」的性能分析能力，集成 Skill 07「step数据对比工具」生成量化对比报告。
>
> **架构说明**: 本 Skill 是原子 Skill 之一。所有原子 Skill 开发完成后，
> 将汇总为端到端的「训练调优」Skill，一键完成日志注入 → 绑核优化 → 显存优化 → 效果对比全流程。

## 触发条件

当用户请求中包含以下关键词时激活本 skill：

- "显存优化"、"bucket_cap_mb 调优"、"static_graph 配置"
- "显存碎片"、"memory-optimize"

## 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」
  └─ 提供 DEBUG 日志注入和性能分析能力
  └─ Phase 1 环境探测中检测静态图/动态图特征
  └─ Phase 4 效果评估中提供日志解析基础

Skill 07「step数据对比工具」
  └─ Phase 4 效果评估中调用本 Skill 生成 Excel 对比报表
  └─ 提取 step 11~300 均值，用于量化优化效果
  └─ 本 Skill 将 Excel 路径附在分析报告中

Skill 01「CPU绑核」(可选前置)
  └─ 建议先完成 CPU 绑核优化，再进行显存优化
  └─ 两者独立，不做强制依赖

Skill 04「通信优化」(协同)
  └─ bucket_cap_mb 和 HCCL_BUFFSIZE 都会影响显存占用，需协调调整
  └─ 建议先完成通信优化，再进行显存优化
```

## 所需输入

| 参数           | 必填 | 说明                                             |
| -------------- | ---- | ------------------------------------------------ |
| `config_file`  | 是   | 训练配置文件路径                                 |
| `npu_count`    | 是   | 每节点 NPU 数量                                  |
| `train_steps`  | 否   | 训练步数，默认 300                               |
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

#### 1.2 检测静态图/动态图特征

通过代码分析判断模型是否支持 static_graph=True：

```bash
# 检查模型是否有动态控制流
grep -r "if.*:" configs_v2/ | grep -v "^#" | head -20
grep -r "while.*:" configs_v2/ | grep -v "^#" | head -20

# 检查是否有 unused parameters
grep -r "find_unused_parameters" configs_v2/ | head -10

# 检查当前 DDP 配置
grep -r "MMDistributedDataParallel" configs_v2/ | head -10
grep -r "bucket_cap_mb" configs_v2/ | head -10
```

**静态图判定规则**:
- 无动态控制流（if/else 分支、动态循环） → 可用 static_graph=True
- 参数使用顺序固定 → 可用 static_graph=True
- 有 unused parameters → 必须 find_unused_parameters=True，不能用 static_graph

#### 1.3 检测当前性能基线

如果已有训练日志，使用 Skill 07 分析当前基线性能：

```bash
python ${SKILL07_DIR}/scripts/parse_training_log.py <baseline_log> <baseline_log> -o baseline.xlsx
```

### Phase 2: 显存优化配置

#### 2.1 DDP 层面优化

**bucket_cap_mb 验证计划**: 测试多组值，对比性能。

| 方案 | bucket_cap_mb | static_graph | gradient_as_bucket_view | 说明                         |
| ---- | ------------- | ------------ | ----------------------- | ---------------------------- |
| D1   | 25            | False        | False                   | 基线（默认值）               |
| D2   | 50            | False        | False                   | 中等桶（参考文档最终值）     |
| D3   | 128           | True/False*  | True                    | 大桶（需先判断静态图可行性） |
| D4   | 256           | True/False*  | True                    | 超大桶（仅在集群稳定时尝试） |

> *static_graph 取值根据 Phase 1.2 检测结果决定

**配套配置**:

```python
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb={bucket_value},        # 按方案填入
    gradient_as_bucket_view={view_value}, # 按方案填入
    static_graph={static_value},          # 按 Phase 1.2 检测填入
    find_unused_parameters=True,          # 保持开启（兼容性）
    broadcast_buffers=False,              # 减少不必要通信
)
```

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

1. **确定 static_graph 取值**（基于 Phase 1.2）
2. **按 D1→D4 顺序执行 bucket_cap_mb 验证**
3. **每组配置训练 300 步，取回日志**
4. **使用 Skill 07 生成对比 Excel**
5. **提取 step 11~300 均值**
6. **确定最优 bucket_cap_mb 后，叠加显存管理参数**

### Phase 3: 效果评估

#### 3.1 显存优化效果评估

使用 Skill 07 对比多组 bucket_cap_mb 的性能：

```bash
# 对比 D1 (25MB) vs D2 (50MB)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_D1> <log_D2> -o compare_D1_D2.xlsx

# 对比 D1 (25MB) vs D3 (128MB)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_D1> <log_D3> -o compare_D1_D3.xlsx

# 对比 D1 (25MB) vs D4 (256MB)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_D1> <log_D4> -o compare_D1_D4.xlsx

# 对比最优 vs 基线
python ${SKILL07_DIR}/scripts/parse_training_log.py <baseline_log> <log_best> -o compare_best.xlsx
```

**评估指标**:

| 指标 | 说明 |
|------|------|
| 平均 step 耗时 | step 11~300 均值 |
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
| OOM 风险 | 降低 PYTORCH_NPU_MEM_FRACTION 或减小 bucket_cap_mb |
| 耗时波动大 | 调整 empty_cache 频率（20/50/100 步） |
| 显存占用过高 | 开启 gradient_as_bucket_view=True |

#### 4.2 输出最终推荐配置

综合显存优化结果，输出最优配置组合：

```bash
# 显存配置
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:256,expandable_segments:False,garbage_collection_threshold:0.8"
export MULTI_STREAM_MEMORY_REUSE=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_MEM_FRACTION=0.85
```

```python
# DDP 配置
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel',
    bucket_cap_mb={best_bucket},
    gradient_as_bucket_view={best_view},
    static_graph={best_static},
    find_unused_parameters=True,
    broadcast_buffers=False,
)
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

# 4. 启动训练（300 步）
bash tools/dist_train.sh {config_file} {npu_count} --work-dir {work_dir}

# 5. 等待训练完成，取回日志
scp {user}@{host}:{log_path} ./local_log.txt
```

### 日志分析

取回日志后，使用 Skill 07 生成对比 Excel：

```bash
python ${SKILL07_DIR}/scripts/parse_training_log.py <log1> <log2> -o output.xlsx -skip 10 -max 300
```

提取 step 11~300 的均值用于对比。

## 验证方案

### 显存优化验证方案

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | 设置 bucket_cap_mb=25，其他参数固定 | 基线性能 |
| 2 | 训练 300 步，取回日志 | 日志文件 log_D1 |
| 3 | 设置 bucket_cap_mb=50 | 预期性能提升 |
| 4 | 训练 300 步，取回日志 | 日志文件 log_D2 |
| 5 | 设置 bucket_cap_mb=128 | 预期性能进一步提升 |
| 6 | 训练 300 步，取回日志 | 日志文件 log_D3 |
| 7 | 设置 bucket_cap_mb=256 | 超大桶（仅集群稳定时尝试） |
| 8 | 训练 300 步，取回日志 | 日志文件 log_D4 |
| 9 | 使用 Skill 07 对比 log_D1/log_D2/log_D3/log_D4 | 确定最优 bucket_cap_mb |
| 10 | 叠加显存管理参数（PYTORCH_NPU_ALLOC_CONF 等） | 验证显存优化效果 |
| 11 | 训练 300 步，取回日志 | 日志文件 log_mem_opt |
| 12 | 对比 log_D1 vs log_mem_opt | 评估显存管理效果 |
| 13 | 生成显存优化对比报告 | 报告文件 |

## L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 显存优化汇总报告模板 | `templates/memory_report.py` | ✅ 已有 | Phase 3 生成汇总报告时 |
| 显存管理优化全过程总结 | `reference/memory-management-optimization-summary.md` | ✅ 已有 | Phase 2 配置显存参数时 |
| bucket_cap_mb 原理与调优 | `reference/ddp-bucket-cap-mb-config-optimization.md` | ✅ 已有 | Phase 2 调整 bucket 参数时 |
| 静态图与动态图配置 | `reference/ddp-static-vs-dynamic-graph-optimization.md` | ✅ 已有 | Phase 1 检测 static_graph 可行性时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/log_analysis_skill/` | ✅ 已有 | Phase 3 生成对比 Excel 时 |
| **Skill 06** | `skill/06-training-debug-log-framework/` | ✅ 已有 | Phase 1 性能分析时 |

## 注意事项

- **static_graph 判定**: 必须先检测模型是否支持静态图，误用会导致梯度同步错误
- **empty_cache 频率**: 不宜过高（20 步会导致 data_time 波动），50 步是平衡点
- **bucket_cap_mb 与通信联动**: bucket_cap_mb 会影响梯度同步频率，与通信优化需协调
- **显存占比预留**: PYTORCH_NPU_MEM_FRACTION 建议 0.85，留 15% 给系统和通信缓冲
- **gradient_as_bucket_view**: 可减少显存占用，但需确保模型参数使用顺序固定

## 示例调用

用户输入：

> 帮我优化显存配置

执行：

1. Phase 1: 环境探测，检测当前配置和 static_graph 可行性
2. Phase 2 显存优化:
   - bucket_cap_mb 25/50/128/256（4 组 × 300 步）
   - 叠加显存管理参数（1 组 × 300 步）
3. Phase 3: 使用 Skill 07 生成对比 Excel，评估效果
4. Phase 4: 输出最优配置组合和汇总报告

**总训练量**: 5 组 × 300 步 = 1500 步
