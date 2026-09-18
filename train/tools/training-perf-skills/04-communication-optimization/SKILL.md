---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: comm-optimize
description: >
  通信优化 Skill。通过调整 HCCL 通信参数（HCCL_BUFFSIZE、HCCL_ALGO 等），
  优化昇腾 NPU 分布式训练的通信效率，集成 Skill 07 生成对比报告。
  当用户提出"通信优化"、"HCCL 配置"、"HCCL_BUFFSIZE 调优"
  或提及"comm-optimize"时，使用当前 skill。
version: 1.0.0
keywords:
  - 通信优化
  - HCCL 配置
  - HCCL_BUFFSIZE
  - HCCL_ALGO
  - HCCL_INTRA_PCIE_ENABLE
  - 通信缓冲区
  - comm-optimize
triggers:
  - 通信优化
  - HCCL 配置
  - HCCL_BUFFSIZE 调优
  - HCCL_ALGO 配置
  - 通信缓冲区
  - comm-optimize
  - communication optimization
  - HCCL tuning
  - multi-node communication
  - cross-machine latency
  - NCCL optimization
  - all-reduce optimization
metadata:
  author: user
  category: optimization
  depends_on:
    - skill-07  # step 数据对比（日志解析 + Excel 报表）
    - skill-06  # 训练 DEBUG 日志框架（可选，用于定位通信瓶颈）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---
# 通信优化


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

> 通过系统性调整 HCCL 通信参数，优化昇腾 NPU 分布式训练的通信效率。
>
> **定位**: 扩展 Skill，基于 Skill 06「训练DEBUG日志框架」的性能分析能力，集成 Skill 07「step数据对比工具」生成量化对比报告。
>
> **架构说明**: 本 Skill 是原子 Skill 之一。所有原子 Skill 开发完成后，
> 将汇总为端到端的「训练调优」Skill，一键完成日志注入 → 绑核优化 → 通信优化 → 效果对比全流程。

## 触发条件

当用户请求中包含以下关键词时激活本 skill：

- "通信优化"、"HCCL 配置"、"HCCL_BUFFSIZE 调优"
- "HCCL_ALGO 配置"、"通信缓冲区"
- "comm-optimize"

## 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」
  └─ 提供 DEBUG 日志注入和性能分析能力
  └─ Phase 1 环境探测中检测通信配置
  └─ Phase 4 效果评估中提供日志解析基础

Skill 07「step数据对比工具」
  └─ Phase 4 效果评估中调用本 Skill 生成 Excel 对比报表
  └─ 提取 step 11~300 均值，用于量化优化效果
  └─ 本 Skill 将 Excel 路径附在分析报告中

Skill 01「CPU绑核」(可选前置)
  └─ 建议先完成 CPU 绑核优化，再进行通信优化
  └─ 两者独立，不做强制依赖

Skill 03「显存优化」(协同)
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

# 检测当前 HCCL 环境变量
env | grep -i HCCL
```

#### 1.2 检测当前通信配置

```bash
# 检测当前 HCCL 配置
env | grep -i HCCL_BUFFSIZE
env | grep -i HCCL_ALGO
env | grep -i HCCL_INTRA_PCIE_ENABLE
env | grep -i HCCL_ASYNC_LAUNCH
```

#### 1.3 检测当前性能基线

如果已有训练日志，使用 Skill 07 分析当前基线性能：

```bash
python ${SKILL07_DIR}/scripts/parse_training_log.py <baseline_log> <baseline_log> -o baseline.xlsx
```

### Phase 2: 通信优化配置

#### 2.1 基础配置

**验证计划**: 分三轮实验，逐步确定最优通信配置组合。

**固定配置**（所有方案共用的基础参数）:

```bash
# 异步启动（必须开启）
export HCCL_ASYNC_LAUNCH=1
```

---

#### 2.2 实验一：HCCL_ALGO 配置 vs 不配置

**目的**: 验证手动指定通信算法的收益。

| 方案 | HCCL_ALGO | 说明 |
|------|-----------|------|
| E1 | 不设置（HCCL 自适应选择） | 基线 |
| E2 | `allreduce=level0:ring;level1:H-D_R/allgather=level0:ring;level1:H-D_R` | 手动指定最优算法 |

> 其他参数固定: HCCL_BUFFSIZE=256（默认值），HCCL_INTRA_PCIE_ENABLE=1

```bash
# E1: 不设置 HCCL_ALGO（基线）
unset HCCL_ALGO
export HCCL_BUFFSIZE=256
export HCCL_ASYNC_LAUNCH=1
export HCCL_INTRA_PCIE_ENABLE=1

# E2: 设置 HCCL_ALGO
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R/allgather=level0:ring;level1:H-D_R"
export HCCL_BUFFSIZE=256
export HCCL_ASYNC_LAUNCH=1
export HCCL_INTRA_PCIE_ENABLE=1
```

---

#### 2.3 实验二：HCCL_INTRA_PCIE_ENABLE 配置 0 vs 1

**目的**: 验证机内 PCIe 通信的收益。

| 方案 | HCCL_INTRA_PCIE_ENABLE | 说明 |
|------|------------------------|------|
| F1 | 0（关闭） | 基线 |
| F2 | 1（开启） | 机内卡间走 PCIe 高速通道 |

> 其他参数固定: HCCL_BUFFSIZE=256（默认值），使用实验一中最优的 HCCL_ALGO 配置

```bash
# F1: 关闭机内 PCIe
export HCCL_INTRA_PCIE_ENABLE=0

# F2: 开启机内 PCIe
export HCCL_INTRA_PCIE_ENABLE=1
```

---

#### 2.4 实验三：HCCL_BUFFSIZE 三组值对比

**目的**: 确定最优通信缓冲区大小。

| 方案 | HCCL_BUFFSIZE | 说明 |
| ---- | ------------- | ----|
| A | 25 | 小缓冲区，适合小模型 |
| B | 128 | 中缓冲区，平衡方案 |
| C | 512 | 大缓冲区，适合大模型 |

> 其他参数固定: 使用实验一/二中最优的 HCCL_ALGO 和 HCCL_INTRA_PCIE_ENABLE 配置

```bash
# A: 小缓冲区
export HCCL_BUFFSIZE=25

# B: 中缓冲区
export HCCL_BUFFSIZE=128

# C: 大缓冲区
export HCCL_BUFFSIZE=512
```

---

#### 2.5 补充通信参数

根据参考文档，补充以下参数（所有实验共用）:

```bash
# Host 缓存容量（MB）
export HOST_CACHE_CAPACITY=16384

# ACLNN 日志级别（1=INFO）
export ACLNN_PRINT_LEVEL=1
```

---

#### 2.6 通信优化执行步骤

按实验一 → 实验二 → 实验三顺序执行，每组配置:

1. **设置环境变量**
2. **启动训练**（300 步）
3. **取回日志**
4. **使用 Skill 07 生成对比 Excel**
5. **提取 step 11~300 均值**
6. **确定最优值后，带入下一轮实验**

### Phase 3: 效果评估

#### 3.1 通信优化效果评估

**实验一评估**: 对比 HCCL_ALGO 配置 vs 不配置

```bash
# 对比 E1 (不设置) vs E2 (手动指定)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_E1> <log_E2> -o compare_algo.xlsx
```

**实验二评估**: 对比 HCCL_INTRA_PCIE_ENABLE 0 vs 1

```bash
# 对比 F1 (关闭) vs F2 (开启)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_F1> <log_F2> -o compare_pcie.xlsx
```

**实验三评估**: 对比三组 HCCL_BUFFSIZE 的性能

```bash
# 对比 A (25MB) vs B (128MB)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_A> <log_B> -o compare_AB.xlsx

# 对比 A (25MB) vs C (512MB)
python ${SKILL07_DIR}/scripts/parse_training_log.py <log_A> <log_C> -o compare_AC.xlsx
```

**综合评估**: 汇总三个实验结果，确定最优通信配置组合。

**评估指标**:

| 指标 | 说明 |
|------|------|
| 平均 step 耗时 | step 11~300 均值 |
| 平均 data_time | step 11~300 均值 |
| P95 step 耗时 | 耗时波动评估 |
| 慢步占比 | >阈值 的步数占比 |
| 通信尖峰 | 通信耗时 >8s 的次数 |

#### 3.2 生成汇总报告

使用模板生成通信优化的汇总报告（见 templates/comm_report.py）。

### Phase 4: 迭代优化

#### 4.1 基于结果调整

根据 Phase 3 评估结果，决定下一步优化方向：

| 现象 | 调整方向 |
|------|----------|
| 通信尖峰多 | 尝试更大 HCCL_BUFFSIZE |
| 通信 launch 开销大 | 尝试更大 bucket_cap_mb（需配合 Skill 03） |
| 跨机通信延迟高 | 确认 HCCL_ALGO 中 level1 使用 H-D_R |
| 多机线性度低 | 综合调整 bucket + HCCL_BUFFSIZE |

#### 4.2 输出最终推荐配置

综合通信优化结果，输出最优配置组合：

```bash
# 通信配置
export HCCL_BUFFSIZE={best_buffsize}
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R/allgather=level0:ring;level1:H-D_R"
export HCCL_ASYNC_LAUNCH=1
export HCCL_INTRA_PCIE_ENABLE=1
export HOST_CACHE_CAPACITY=16384
export ACLNN_PRINT_LEVEL=1
```

## 训练执行

### SSH 远程训练

如果训练在远程机器执行，使用 SSH 方式：

```bash
# 1. 连接远程机器
ssh {user}@{host}

# 2. 进入代码目录
cd {code_path}

# 3. 设置环境变量（通信优化）
export HCCL_BUFFSIZE={value}
export HCCL_ALGO="allreduce=level0:ring;level1:H-D_R/allgather=level0:ring;level1:H-D_R"
export HCCL_ASYNC_LAUNCH=1
export HCCL_INTRA_PCIE_ENABLE=1
export HOST_CACHE_CAPACITY=16384
export ACLNN_PRINT_LEVEL=1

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

### 通信优化验证方案

#### 实验一：HCCL_ALGO 配置 vs 不配置（2 组 × 300 步）

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 1 | HCCL_ALGO 不设置，HCCL_BUFFSIZE=256 | 基线性能 |
| 2 | 训练 300 步，取回日志 | 日志文件 log_E1 |
| 3 | HCCL_ALGO="allreduce=level0:ring;level1:H-D_R/..." | 预期性能提升 |
| 4 | 训练 300 步，取回日志 | 日志文件 log_E2 |
| 5 | 使用 Skill 07 对比 log_E1 vs log_E2 | 量化 HCCL_ALGO 收益 |

#### 实验二：HCCL_INTRA_PCIE_ENABLE 0 vs 1（2 组 × 300 步）

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 6 | HCCL_INTRA_PCIE_ENABLE=0（使用实验一最优 HCCL_ALGO） | 基线性能 |
| 7 | 训练 300 步，取回日志 | 日志文件 log_F1 |
| 8 | HCCL_INTRA_PCIE_ENABLE=1 | 预期机内通信提升 |
| 9 | 训练 300 步，取回日志 | 日志文件 log_F2 |
| 10 | 使用 Skill 07 对比 log_F1 vs log_F2 | 量化 PCIe 收益 |

#### 实验三：HCCL_BUFFSIZE 三组值对比（3 组 × 300 步）

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 11 | HCCL_BUFFSIZE=25（使用实验一/二最优配置） | 基线性能 |
| 12 | 训练 300 步，取回日志 | 日志文件 log_A |
| 13 | HCCL_BUFFSIZE=128 | 预期性能提升 |
| 14 | 训练 300 步，取回日志 | 日志文件 log_B |
| 15 | HCCL_BUFFSIZE=512 | 预期性能进一步提升 |
| 16 | 训练 300 步，取回日志 | 日志文件 log_C |
| 17 | 使用 Skill 07 对比 log_A/log_B/log_C | 确定最优 HCCL_BUFFSIZE |

#### 通信优化汇总

| 步骤 | 操作 | 预期结果 |
|------|------|----------|
| 18 | 综合实验一/二/三结果，确定最优通信配置组合 | 最优 HCCL_ALGO + HCCL_INTRA_PCIE_ENABLE + HCCL_BUFFSIZE |
| 19 | 生成通信优化对比报告 | 报告文件 |

## L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 通信优化汇总报告模板 | `templates/comm_report.py` | ✅ 已有 | Phase 3 生成汇总报告时 |
| 通信配置优化全过程总结 | `reference/communication-config-optimization-summary.md` | ✅ 已有 | Phase 2 配置通信参数时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/log_analysis_skill/` | ✅ 已有 | Phase 3 生成对比 Excel 时 |
| **Skill 06** | `skill/06-training-debug-log-framework/` | ✅ 已有 | Phase 1 性能分析时 |

## 注意事项

- **HCCL_ALGO 语法**: level0 指机内，level1 指跨机，用 `;` 分隔不同集合通信操作
- **HCCL_BUFFSIZE 与显存联动**: 缓冲区大小会影响显存占用，需与 Skill 03 协调
- **多机规模影响**: 通信优化在 8 机/16 机场景下的收益远大于 2 机/4 机
- **HCCL_ASYNC_LAUNCH**: 必须开启，可提升通信 launch 效率
- **HOST_CACHE_CAPACITY**: 建议 16384MB，可根据机器内存调整

## 示例调用

用户输入：

> 帮我优化通信配置

执行：

1. Phase 1: 环境探测，检测当前 HCCL 配置
2. Phase 2 通信优化:
   - 实验一: HCCL_ALGO 配置 vs 不配置（2 组 × 300 步）
   - 实验二: HCCL_INTRA_PCIE_ENABLE 0 vs 1（2 组 × 300 步）
   - 实验三: HCCL_BUFFSIZE 25/128/512（3 组 × 300 步）
3. Phase 3: 使用 Skill 07 生成对比 Excel，评估效果
4. Phase 4: 输出最优配置组合和汇总报告

**总训练量**: 7 组 × 300 步 = 2100 步
