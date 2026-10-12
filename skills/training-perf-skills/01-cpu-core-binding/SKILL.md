---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "CPU绑核"
description: |
  昇腾 NPU 训练 CPU 绑核优化 Skill。自动化完成：
    Phase 1 - 环境探测与权限检测（宿主机 root 权限、CPU 拓扑）
    Phase 2 - 生成绑核配置与代码注入（4 段绑核：enqueue/dequeue、NPU 亲和性、DataLoader、Python 进程）
    Phase 3 - SSH 远程训练执行（注入 DEBUG 日志、启动训练、取回日志）
    Phase 4 - 绑核效果评估（集成 Skill 07 生成对比 Excel、分析单步耗时）
    Phase 5 - 迭代优化（多方案对比、自动推荐最优方案）
  
  **适用范围**: 仅针对昇腾 NPU 训练优化，不适用于 GPU 训练。
  所有性能优化 Skill 均基于 NPU 环境设计和验证。
keywords:
  - CPU绑核
  - CPU affinity
  - 绑核优化
  - NPU训练
  - 昇腾
  - NUMA
  - membind
  - dataloader绑核
  - python绑核
  - enqueue
  - dequeue
  - workqueue
  - 线性度
  - step耗时
  - 性能优化
triggers:
  - 绑核
  - CPU绑核
  - 绑核优化
  - CPU affinity
  - NUMA
  - membind
  - 训练慢
  - 线性度差
  - 多机性能差
  - step 耗时高
  - spike 多
  - NPU 训练优化
  - 昇腾调优
  - CPU绑核
  - core binding
  - CPU pinning
  - training slow
  - poor scalability
  - multi-node performance
  - high step latency
  - spike detection
  - NPU training optimization
  - linear scaling
version: "1.0.0"
author: "Performance Engineering Team"
last_updated: "2026-09-05"
compatibility:
  hardware:
    - Huawei Ascend NPU (560T / 752T / 910B)
  cpu:
    - ARM (Kunpeng 920 / Kunpeng 930)
    - x86 (Intel Xeon / AMD EPYC)
  python: ">= 3.8"
  frameworks:
    - mmengine >= 0.7.0
    - PyTorch >= 2.0
related_skills:
  - name: "训练DEBUG日志框架"
    path: "skill/06-training-debug-log-framework/"
    relationship: "基础依赖 — Skill 06 是独立的基础 Skill，本 Skill 在其 Phase 2 中集成 DEBUG 日志注入。Skill 06 可独立使用，不依赖本 Skill。"
  - name: "step数据对比工具"
    path: "skill/07-step-data-comparison-tool/"
    relationship: "工具依赖 — Phase 4 集成，生成绑核方案对比 Excel。Skill 07 可独立使用。"
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# CPU 绑核优化 — 操作手册

> **Skill 版本**: 1.0.0
> **适用场景**: 昇腾 NPU 大模型训练（mmengine/MMDetection3D 体系）
> **核心能力**: 环境探测 → 绑核配置 → 训练验证 → 效果评估 → 迭代优化

> **定位**: 扩展 Skill，基于 Skill 06「训练DEBUG日志框架」的日志注入能力，
> 专注于 CPU 绑核优化场景。Skill 06 可独立用于任何训练工程的性能分析，
> 本 Skill 在其基础上增加绑核配置、多方案对比、自动迭代优化等能力。
>
> **架构说明**: 本 Skill 是原子 Skill 之一。所有原子 Skill 开发完成后，
> 将汇总为端到端的「训练调优」Skill，一键完成日志注入 → 绑核优化 → 效果对比全流程。

---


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
- ❌ 在迭代优化未全部完成时生成"部分报告"
- ❌ 在迭代优化未全部完成时输出"初步结论"
- ❌ 使用"优化进行中"等模糊表述来掩盖未完成状态
- ❌ 为了快速输出而跳过必要的迭代轮次

**正确做法：**
- ✅ 严格按照迭代优化方案，完成所有轮次的所有方案
- ✅ 所有轮次完成后，统一生成完整报告
- ✅ 如果某个方案被跳过（如 OOM、权限不足），必须明确说明原因并记录
- ✅ 报告必须基于完整的迭代数据，不允许"部分数据 + 推测"

### 迭代完成检查点

在每轮迭代完成后，必须确认以下条件全部满足才能进入下一轮：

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
| 轮次 | 方案 | 状态 | 完成度 | 关键指标 | 收益 | 备注 |
|------|------|------|--------|---------|------|------|
| 基线 | 不绑核 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | — | — |
| 迭代 1 | 方案 A（基础绑核） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | X% | — |
| 迭代 1 | 方案 B（优化绑核） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Y% | — |
| 迭代 2 | 方案 C（精细调优） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Z% | — |
| 综合报告 | — | ❌/⏳/✅ | 0-100% | — | — | 需等待所有迭代完成 |
```

**规则：**
1. 每次执行一个方案后，必须更新状态表
2. 在生成报告前，必须检查状态表，确认所有方案都已完成
3. 如果有方案未完成，必须继续执行，不能生成报告

### 报告生成前置条件

**在生成任何报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 基线训练已完成 | □ | 日志已收集，数据已提取 |
| 所有迭代轮次已完成 | □ | 每个方案都已训练验证 |
| 所有方案数据已汇总 | □ | 对比表格已填写完整 |
| 最优方案已确定 | □ | 基于完整数据得出结论 |

**如果任何一项未满足：**
- ❌ **禁止生成报告**
- ❌ **禁止输出"部分报告"或"初步结论"**
- ✅ **必须回到未完成的迭代继续执行**

**违反此规则的后果：**
- 报告结论不可靠
- 可能导致选择次优方案
- 用户可能基于错误结论做出决策

---

## 〇、Skill 总体流程

```
┌──────────────────────────────────────────────────────────────────────┐
│                      CPU绑核优化 — 五阶段流程                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Phase 1: 环境探测与权限检测                                          │
│    └─ 检测宿主机 root 权限（决定能否执行 enqueue/dequeue 绑核）          │
│    └─ 探测 CPU 拓扑（核心数、NUMA 节点分布）                            │
│    └─ 计算每 Rank 可用核心数                                           │
│    └─ 输出: 环境信息报告 + 可用绑核方案列表                              │
│                              ↓                                       │
│  Phase 2: 生成绑核配置 & 代码注入                                      │
│    └─ 根据权限生成绑核参数（4 段分配比例）                                │
│    └─ 生成/修改启动脚本（环境变量 + cp 覆盖文件）                         │
│    └─ 集成 Skill 06 注入 DEBUG 日志                                    │
│    └─ 输出: 修改后的启动脚本 + 覆盖文件 + 绑核配置文档                   │
│                              ↓                                       │
│  Phase 3: SSH 远程训练执行                                             │
│    └─ 连接用户 NPU 环境                                                │
│    └─ 执行绑核脚本（如有 root 权限）                                     │
│    └─ 启动训练至指定步数（默认 200 步）                                   │
│    └─ 终止训练，取回日志到本地                                          │
│    └─ 输出: 本地训练日志文件                                            │
│                              ↓                                       │
│  Phase 4: 绑核效果评估                                                 │
│    └─ 集成 Skill 07 生成对比 Excel                                     │
│    └─ 提取 step 11~200 平均单步耗时                                     │
│    └─ 对比绑核前后 / 不同方案的效果                                      │
│    └─ 输出: 绑核效果对比报告（含 Excel 路径）                             │
│                              ↓                                       │
│  Phase 5: 迭代优化（可选）                                              │
│    └─ 基于评估结果，自动调整绑核方案                                      │
│    └─ 重复 Phase 2-4 验证新方案                                         │
│    └─ 输出: 最优绑核方案推荐 + 汇总对比报告                                │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 一、Phase 1：环境探测与权限检测

> **⚠️ 重要：绑核文件识别规则**
> 
> 在扫描启动脚本和代码目录时，**只分析**以下与 CPU 绑核直接相关的文件：
> - ✅ `worker.py`（DataLoader worker 绑核）
> - ✅ `local_elastic_agent.py`（Python 进程绑核）
> - ✅ `CPU_AFFINITY_CONF`（NPU 亲和性配置环境变量）
> - ✅ `bind_wq.sh`（enqueue/dequeue 绑核脚本）
> 
> **忽略**以下文件（即使它们出现在 `BIND_CORE_DIR` 相关的 cp 命令中）：
> - ❌ `syncbatchnorm.py`、`batchnorm.py`、`_functions.py`（这些是 syncBN 优化，与 CPU 绑核无关）
> - ❌ 其他与 BatchNorm、同步通信相关的文件
> 
> **判断标准**：文件名和功能，而非变量名。`BIND_CORE_DIR` 变量可能包含非绑核文件。

### 1.1 权限检测

> **⚠️ 重要规则**: 默认假设用户 **无宿主机 root 权限**（如 ModelArts 环境）。需主动询问或检测。

```
步骤 1.1.1: 询问用户权限情况
  向用户确认以下信息:
    - 是否有宿主机 root 权限？（影响能否执行 enqueue/dequeue 绑核）
    - 是否可以提供 SSH 远程登录信息？（影响能否自动执行训练）
    - 是否在 ModelArts 等云平台环境？（通常无 root 权限）

步骤 1.1.2: 自动检测权限（如有 SSH 访问）
  # 检测 root 权限
  ssh user@host "sudo -n true 2>/dev/null && echo 'ROOT_OK' || echo 'NO_ROOT'"

  # 检测 workqueue 文件系统可写性
  ssh user@host "test -w /sys/devices/virtual/workqueue/ && echo 'WQ_OK' || echo 'WQ_RO'"

  权限判断结果:
    ROOT_OK + WQ_OK  → 可执行完整 4 段绑核（含 enqueue/dequeue）
    NO_ROOT 或 WQ_RO → 跳过 enqueue/dequeue 绑核，仅执行 3 段绑核
```

### 1.2 CPU 拓扑探测

```
步骤 1.2.1: 获取 CPU 核心数
  ssh user@host "nproc"
  # 或
  ssh user@host "lscpu | grep '^CPU(s):'"

步骤 1.2.2: 获取 NUMA 节点信息
  ssh user@host "numactl --hardware"
  # 关注:
  #   - available: N nodes (节点数)
  #   - node X cpus: Y,Z,... (每个节点的 CPU 核心列表)
  #   - node X size: XXXX MB (每个节点的内存大小)

步骤 1.2.3: 获取 NPU 设备信息
  ssh user@host "npu-smi info"
  # 关注:
  #   - NPU 数量（如 16 卡）
  #   - 每个 NPU 对应的 NUMA 节点

步骤 1.2.4: 计算每 Rank 可用核心数
  total_cpus = CPU 总核心数（如 320）
  npu_count = NPU 数量（如 16）
  cores_per_rank = total_cpus / npu_count  # 如 320/16 = 20

步骤 1.2.5: 生成环境信息报告
  ┌────────────────────────────────────────────────────────────┐
  │ 环境信息报告                                                │
  ├────────────────────────────────────────────────────────────┤
  │ CPU 总核心数: {total_cpus}                                  │
  │ NPU 数量: {npu_count}                                       │
  │ 每 Rank 可用核心数: {cores_per_rank}                         │
  │ NUMA 节点数: {numa_nodes}                                   │
  │ 宿主机 root 权限: {has_root}                                │
  │ 可用绑核段数: {bind_segments} (3 或 4)                       │
  └────────────────────────────────────────────────────────────┘
```

### 1.3 绑核方案生成 — 逐轮迭代优化

> **核心策略**: 采用**逐轮迭代、贪心搜索**方式，每轮只调整一个维度的比例，
> 取最优结果作为下一轮的起点，逐步逼近最优绑核方案。
> 每轮训练步数建议 100 步（step 11~100 统计），快速对比。

```
═══════════════════════════════════════════════════════════════════════════
  迭代优化流程（4 段分配: 预留/enqueue : NPU : DL : Python）
  以每 Rank 20 核为例
═══════════════════════════════════════════════════════════════════════════

  ┌─────────────────────────────────────────────────────────────────────┐
  │ 第 1 轮: DL vs Python 比例对比（固定 预留=4, NPU=4）                   │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 基准: 4:4:6:6   (DL=6, Python=6)                                    │
  │ 方案A: 4:4:4:8   (DL 减 2 → Python 加 2)                            │
  │ 方案B: 4:4:8:4   (DL 加 2 → Python 减 2)                            │
  │                                                                      │
  │ → 3 种方案各训练 100 步，取 step 均值最优者                             │
  │ → 假设最优为 4:4:4:8                                                  │
  └─────────────────────────────────────────────────────────────────────┘
                                ↓
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 第 2 轮: 预留/enqueue 优化（固定 NPU=4，基于上轮最优 4:4:4:8）          │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 将 预留 从 4 减为 2，省下的 2 核分别给 DL 或 Python:                    │
  │ 方案C: 2:4:6:8   (预留省 2 → DL 加 2)                                │
  │ 方案D: 2:4:4:10  (预留省 2 → Python 加 2)                             │
  │                                                                      │
  │ → 方案C + 方案D + 上轮最优(4:4:4:8)，三者取最优                         │
  │ → 假设最优为 2:4:4:10                                                 │
  └─────────────────────────────────────────────────────────────────────┘
                                ↓
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 第 3 轮: NPU 绑核数缩减（基于上轮最优 2:4:4:10）                        │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 将 NPU 从 4 减为 2，省下的 2 核分别给 DL 或 Python:                    │
  │ 方案E: 2:2:6:10  (NPU 省 2 → DL 加 2)                                │
  │ 方案F: 2:2:4:12  (NPU 省 2 → Python 加 2)                             │
  │                                                                      │
  │ → 方案E + 方案F + 上轮最优(2:4:4:10)，三者取最优                        │
  │ → 假设最优为 2:2:4:12                                                 │
  └─────────────────────────────────────────────────────────────────────┘
                                ↓
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 第 4 轮: NPU 绑核数增加（基于上轮最优）                                 │
  ├─────────────────────────────────────────────────────────────────────┤
  │ 将 NPU 从当前值调为 6，多出的 2 核从 DL 或 Python 扣除:                 │
  │ 方案G: 2:6:2:10  (NPU 加 2 → DL 减 2，基于 2:4:4:10)                  │
  │ 方案H: 2:6:4:8   (NPU 加 2 → Python 减 2，基于 2:4:4:10)              │
  │                                                                      │
  │ → 方案G + 方案H + 上轮最优，三者取最优                                  │
  │ → 得到最终最优方案                                                     │
  └─────────────────────────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════
  迭代规则
═══════════════════════════════════════════════════════════════════════════

  1. 每轮只调整一个维度，其他维度保持上轮最优值
  2. 每轮对比 2~3 种方案（新方案 + 上轮最优作为基线）
  3. 取 step 11~100 均值最低者为该轮最优
  4. 该轮最优作为下一轮的起点
  5. 全部轮次完成后，输出全局最优方案

  核心原则:
  - Python 主进程 > DataLoader > NPU 调度
  - Python 主进程是 CPU 资源的主要消费者，应分配最多核心
  - NPU 计算在 NPU 芯片上执行，CPU 侧主要是调度，2~4 核即可
  - DataLoader 核数适中即可，过多挤占 Python 主进程资源
```

#### 迭代方案汇总表

| 轮次 | 调整维度 | 候选方案 | 对比基线 | 候选数 |
|---|---|---|---|---|
| 第 1 轮 | DL ↔ Python | 4:4:6:6 / 4:4:4:8 / 4:4:8:4 | — | 3 |
| 第 2 轮 | 预留/enqueue | 上轮最优 / 2:4:DL+2:Py / 2:4:DL:Py+2 | 第 1 轮最优 | 2~3 |
| 第 3 轮 | NPU ↓ | 上轮最优 / 2:2:DL+2:Py / 2:2:DL:Py+2 | 第 2 轮最优 | 2~3 |
| 第 4 轮 | NPU ↑ | 上轮最优 / 2:6:DL-2:Py / 2:6:DL:Py-2 | 第 3 轮最优 | 2~3 |

> **总训练次数**: 约 9~12 次（每轮 3 次 × 4 轮），每次 100 步
> **预计总耗时**: 视单步耗时而定，单 die 约 3~5 小时

---

## 二、Phase 2：生成绑核配置 & 代码注入

### 2.1 环境变量配置

在启动脚本中设置以下环境变量：

```bash
# ============================================================================
# CPU 绑核配置（4 段分配）
# ============================================================================
# 每 Rank 可用核心数（根据实际 CPU 拓扑计算）
export DIE_CPU_COUNT=20      # 每 Rank 核心数（如 320核/16NPU = 20）
export DIE_COUNT=16          # NPU 数量（Rank 数）

# 4 段分配（根据权限和方案调整）
# ┌─────────────────────────────────────────────────────────────────────┐
# │ 有 root 权限:  enqueue/dequeue : NPU : DataLoader : Python         │
# │ 无 root 权限:  预留(不使用)     : NPU : DataLoader : Python         │
# └─────────────────────────────────────────────────────────────────────┘

# 无 root 权限时的默认配置（方案 b: 2:4:4:10）
export RESERVED_CPU_COUNT=2       # 预留核心数（无 root 权限时，前 2 核不使用）
export NPU_CPU_COUNT=4            # NPU 亲和性绑核核心数
export DATA_WORKER_CPU_COUNT=8    # DataLoader worker 绑核核心数（workers_per_gpu=8，每 worker 1 核）
export PYTHON_CPU_COUNT=10        # Python 进程绑核核心数

# 有 root 权限时的配置示例（方案 d: 4:4:2:10）
# export RESERVED_CPU_COUNT=0     # 无预留
# export NPU_CPU_COUNT=4          # NPU 亲和性绑核核心数
# export DATA_WORKER_CPU_COUNT=2  # DataLoader worker 绑核核心数
# export PYTHON_CPU_COUNT=10      # Python 进程绑核核心数

# CPU 核心分配示意（以每 Rank 20 核为例，无 root 权限）:
#   核 0~1:   预留不使用
#   核 2~5:   NPU 亲和性绑核
#   核 6~9:   DataLoader worker 绑核
#   核 10~19: Python 进程绑核
```

### 2.2 生成 CPU_AFFINITY_CONF

启动脚本中自动生成 NPU 绑核配置：

```bash
# 根据 RESERVED_CPU_COUNT 和 NPU_CPU_COUNT 生成 CPU_AFFINITY_CONF
npu_cpu_start=$RESERVED_CPU_COUNT
npu_cpu_end=$((RESERVED_CPU_COUNT + NPU_CPU_COUNT - 1))
cpu_affinity_conf="1"
for ((die_index=0; die_index < DIE_COUNT; die_index++)); do
    die_offset=$((die_index * DIE_CPU_COUNT))
    cpu_affinity_conf="${cpu_affinity_conf},npu${die_index}:$((npu_cpu_start + die_offset))-$((npu_cpu_end + die_offset))"
done
export CPU_AFFINITY_CONF="$cpu_affinity_conf"
echo "CPU_AFFINITY_CONF=$CPU_AFFINITY_CONF"
```

### 2.3 代码注入（2 个关键文件 + 1 个脚本）

> **核心原则**: 在**业务代码目录**中创建绑核文件，
> 启动训练时由启动脚本 **cp 覆盖**到 PyTorch 框架目录。
> 这样业务代码拥有绑核逻辑的控制权，框架升级不会覆盖绑核代码。

> **业务代码目录查找**:
> - 优先查找启动脚本中是否已定义 `BIND_CORE_DIR` 或类似变量
> - 常见路径：`$ROOT_DIR/npu_plugin/bind_core_opt/`
> - 如果目录不存在，需根据启动脚本中的路径自行创建
> - 如果启动脚本中未定义，可在业务代码根目录下创建 `npu_plugin/bind_core_opt/`

> **绑核文件识别**:
> - ✅ 绑核相关文件：`worker.py`（DataLoader 绑核）、`local_elastic_agent.py`（Python 进程绑核）、`CPU_AFFINITY_CONF`（NPU 亲和性配置）
> - ❌ 非绑核文件：`syncbatchnorm.py`、`batchnorm.py`、`_functions.py`（这些是 syncBN 优化，与 CPU 绑核无关）
> - 判断依据：文件名和功能，而非 `BIND_CORE_DIR` 变量名（该变量可能包含非绑核文件）

绑核需要创建/覆盖以下文件：

```
┌──────────────────────────────────────────────────────────────────────────┐
│ 业务代码目录: $ROOT_DIR/npu_plugin/bind_core_opt/                       │
│                                                                          │
│ 文件 1: worker.py（DataLoader worker 绑核）                               │
│   来源: 基于 PyTorch 框架 $TORCH_PATH/utils/data/_utils/worker.py        │
│   注入位置: _worker_loop() 函数内，signal handler 设置后                     │
│ 注入代码:                                                                 │
│   local_rank = int(os.environ.get("LOCAL_RANK", 0))                      │
│   reserved_cpu_count = int(os.environ.get("RESERVED_CPU_COUNT", "2"))    │
│   npu_cpu_count = int(os.environ.get("NPU_CPU_COUNT", "4"))              │
│   data_worker_cpu_count = int(os.environ.get("DATA_WORKER_CPU_COUNT", "8"))│
│   die_cpu_count = int(os.environ.get("DIE_CPU_COUNT", "20"))             │
│   data_worker_cpu_start = reserved_cpu_count + npu_cpu_count             │
│   data_worker_cpu_end = data_worker_cpu_start + data_worker_cpu_count - 1│
│   start_cpu = local_rank * die_cpu_count + data_worker_cpu_start         │
│   end_cpu = local_rank * die_cpu_count + data_worker_cpu_end + 1         │
│   cpus = list(range(start_cpu, end_cpu))                                 │
│   os.sched_setaffinity(0, cpus)                                          │
│   print("worker bound to cpus={}".format(cpus))                          │
├──────────────────────────────────────────────────────────────────────────┤
│ 文件 2: local_elastic_agent.py（Python 进程绑核）                          │
│   来源: 基于 PyTorch 框架 $TORCH_PATH/distributed/elastic/agent/server/   │
│         local_elastic_agent.py                                            │
│   注入位置: _assign_workers() 方法内，构建 worker_args 时                    │
│ 注入代码:                                                                 │
│   reserved_cpu_count = int(os.environ.get("RESERVED_CPU_COUNT", "2"))    │
│   npu_cpu_count = int(os.environ.get("NPU_CPU_COUNT", "4"))              │
│   data_worker_cpu_count = int(os.environ.get("DATA_WORKER_CPU_COUNT", "8"))│
│   python_cpu_count = int(os.environ.get("PYTHON_CPU_COUNT", "10"))       │
│   die_cpu_count = int(os.environ.get("DIE_CPU_COUNT", "20"))             │
│   python_cpu_start = reserved_cpu_count + npu_cpu_count + data_worker_cpu_count│
│   python_cpu_end = python_cpu_start + python_cpu_count - 1               │
│   cpu_start = local_rank * die_cpu_count + python_cpu_start              │
│   cpu_end = local_rank * die_cpu_count + python_cpu_end                  │
│   cpu_list = str(cpu_start) + '-' + str(cpu_end)                         │
│   worker_args.insert(0, "--physcpubind=" + cpu_list)                     │
│   print("python bound to cpus={}".format(cpu_list))                      │
├──────────────────────────────────────────────────────────────────────────┤
│ 文件 3: bind_wq.sh（enqueue/dequeue 绑核，需 root 权限）                   │
│ 执行方式: sudo bash bind_wq.sh                                           │
│ 作用: 将 workqueue 的 send_wq 和 fair_wq 绑定到指定 CPU 核心              │
│ 模板: ${SKILL_DIR}/templates/bind_wq.sh                                  │
└──────────────────────────────────────────────────────────────────────────┘
```

### 2.4 启动脚本模板

完整的启动脚本模板参见 `templates/bind_train.sh`，核心结构：

```bash
#!/bin/bash
# ============================================================================
# CPU 绑核训练启动脚本
# ============================================================================

# 1. 环境探测
source /etc/os-release
echo "OS: $PRETTY_NAME"
nproc
numactl --hardware

# 2. 权限检测
HAS_ROOT=$(sudo -n true 2>/dev/null && echo "YES" || echo "NO")
echo "Has root: $HAS_ROOT"

# 3. 绑核配置（根据权限选择方案）
if [ "$HAS_ROOT" = "YES" ]; then
    # 有 root 权限：执行完整 4 段绑核
    export RESERVED_CPU_COUNT=0
    export NPU_CPU_COUNT=4
    export DATA_WORKER_CPU_COUNT=2
    export PYTHON_CPU_COUNT=10
else
    # 无 root 权限：跳过 enqueue/dequeue，前 2 核预留
    export RESERVED_CPU_COUNT=2
    export NPU_CPU_COUNT=4
    export DATA_WORKER_CPU_COUNT=4
    export PYTHON_CPU_COUNT=10
fi
export DIE_CPU_COUNT=20
export DIE_COUNT=16

# 4. 生成 CPU_AFFINITY_CONF（NPU 亲和性配置）
# 绑核16die（每die 20核，共320核）
# 每20核分配策略（以0~19为例）：
#   0~3核预留不使用              (RESERVED_CPU_COUNT=4)
#   4~7核给NPU                   (NPU_CPU_COUNT=4, 写入CPU_AFFINITY_CONF)
#   8~13核给dataloader worker     (DATA_WORKER_CPU_COUNT=6, worker.py使用)
#   14~19核给python进程          (PYTHON_CPU_COUNT=6, local_elastic_agent.py使用)
npu_cpu_start=$RESERVED_CPU_COUNT
npu_cpu_end=$((RESERVED_CPU_COUNT + NPU_CPU_COUNT - 1))
cpu_affinity_conf="1"
for ((die_index=0; die_index < DIE_COUNT; die_index++)); do
    die_offset=$((die_index * DIE_CPU_COUNT))
    cpu_affinity_conf="${cpu_affinity_conf},npu${die_index}:$((npu_cpu_start + die_offset))-$((npu_cpu_end + die_offset))"
done
export CPU_AFFINITY_CONF="$cpu_affinity_conf"
echo "CPU_AFFINITY_CONF=$CPU_AFFINITY_CONF"

# 5. 执行 enqueue/dequeue 绑核（需 root 权限）
if [ "$HAS_ROOT" = "YES" ]; then
    echo "Executing enqueue/dequeue binding..."
    sudo bash ${BIND_CORE_DIR}/bind_wq.sh
fi

# 6. 覆盖框架文件（从业务代码目录 cp 到 PyTorch 框架目录）
BIND_CORE_DIR=$ROOT_DIR/npu_plugin/bind_core_opt
TORCH_PATH=$(pip show torch | grep Location | awk '{print $2"/torch"}')
# worker.py → DataLoader worker 绑核
cp -rf $BIND_CORE_DIR/worker.py $TORCH_PATH/utils/data/_utils/
# local_elastic_agent.py → Python 进程绑核
cp -rf $BIND_CORE_DIR/local_elastic_agent.py $TORCH_PATH/distributed/elastic/agent/server/

# 7. 启动训练
# ...（标准训练启动命令）
```

### 2.5 执行前确认清单

> **⚠️ 重要规则**: 在执行绑核修改或训练验证前，必须给出关键任务信息供用户确认。

```
┌──────────────────────────────────────────────────────────────────────┐
│ 执行前确认清单                                                        │
├──────────────────────────────────────────────────────────────────────┤
│ 请确认以下操作是否执行：                                                │
│                                                                      │
│ [ ] 1. 修改启动脚本（添加绑核环境变量）                                  │
│ [ ] 2. 覆盖框架文件（worker.py, local_elastic_agent.py）                │
│ [ ] 3. 执行 enqueue/dequeue 绑核（需 root 权限，如无可跳过）              │
│ [ ] 4. 注入 DEBUG 日志（集成 Skill 06）                                 │
│ [ ] 5. 启动训练（至 {train_steps} 步）                                  │
│ [ ] 6. 取回训练日志到本地                                               │
│ [ ] 7. 生成绑核效果对比报告（集成 Skill 07）                              │
│                                                                      │
│ 绑核方案: {bind_scheme}                                               │
│   - 预留核心: {reserved}                                               │
│   - NPU 绑核: {npu_cores}                                              │
│   - DataLoader 绑核: {dl_cores}                                        │
│   - Python 绑核: {python_cores}                                        │
│                                                                      │
│ SSH 连接: {ssh_info}                                                   │
│ 代码路径: {code_path}                                                  │
│ 训练日志路径: {log_path}                                               │
│                                                                      │
│ 是否继续执行？(y/n)                                                     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 三、Phase 3：SSH 远程训练执行

### 3.1 连接信息收集

| 信息项 | 必需 | 说明 |
|--------|------|------|
| SSH 地址 | ✅ | 如 `user@10.x.x.x` |
| SSH 端口 | ⚠️ | 默认 22 |
| 认证方式 | ✅ | 密码 / SSH key |
| 代码路径 | ✅ | 远程服务器上的工程根目录 |
| 启动命令 | ✅ | 完整启动命令（含脚本路径和参数） |
| 日志输出路径 | ✅ | 训练日志输出目录 |
| 训练步数 | ⚠️ | 默认 200 步 |
| 宿主机 root 权限 | ⚠️ | 已在 Phase 1 检测 |

### 3.2 训练执行流程

```bash
# 步骤 1: SSH 连接
ssh user@host -p port

# 步骤 2: 进入代码目录
cd /path/to/project

# 步骤 3: 执行绑核（如有 root 权限）
if [ "$HAS_ROOT" = "YES" ]; then
    sudo bash ${BIND_CORE_DIR}/bind_wq.sh
fi

# 步骤 4: 启动训练（后台运行）
nohup bash tools/dist_train.sh configs/xxx.py 8 \
    --work-dir /path/to/workdir > /path/to/workdir/train.log 2>&1 &

# 步骤 5: 等待训练进程启动（约 30~60s）
sleep 30
# 等待 dataloader worker 进程出现
while ! pgrep -f "pt_data_worker" > /dev/null 2>&1; do
    echo "等待 dataloader worker 启动..."
    sleep 5
done

# 步骤 6: 绑核生效验证（⚠️ 关键步骤）
# 抽查 local_rank=0 的进程，验证 CPU 亲和性是否与配置一致

# 6.1 找到 local_rank=0 的 python 主进程 PID
#     训练启动后，每个 rank 对应一个 python 进程
#     通过 NPU 设备关联找到 local_rank=0 的进程
RANK0_PID=$(npu-smi info 2>/dev/null | awk '/PID/{print $2; exit}')
# 或通过环境变量查找
RANK0_PID=$(ps aux | grep "train.py" | grep "LOCAL_RANK=0" | awk '{print $2}' | head -1)

# 6.2 找到 local_rank=0 的 dataloader worker 进程 PID
#     worker 进程名通常为 pt_data_worker 或 python 子进程
WORKER_PIDS=$(ps --ppid $RANK0_PID -o pid= 2>/dev/null | head -4)
# 或通过进程名查找
WORKER_PIDS=$(pgrep -f "pt_data_worker" | head -4)

# 6.3 查看各进程的 CPU 亲和性
echo "=== 绑核验证 (local_rank=0) ==="
echo "Python 主进程 (PID=$RANK0_PID):"
taskset -pc $RANK0_PID
# 输出示例: pid 12345's current affinity list: 10-19

echo ""
echo "DataLoader worker 进程:"
for wpid in $WORKER_PIDS; do
    echo "  Worker PID=$wpid: $(taskset -pc $wpid)"
done
# 输出示例:
#   Worker PID=12346: pid 12346's current affinity list: 6-9
#   Worker PID=12347: pid 12347's current affinity list: 6-9

# 6.4 与预期配置对比
# 预期（以方案 b 2:4:4:10 为例，local_rank=0）:
#   Python 主进程: 10-19
#   DataLoader worker: 6-9
#   NPU 进程: 2-5（可通过 taskset -pc 查 NPU 相关进程）

# 6.5 记录验证结果
BIND_VERIFY_RESULT="PASS"  # 或 "FAIL"
BIND_VERIFY_DETAIL=""
# 对比逻辑:
#   if actual_python_cpus == expected_python_cpus && actual_worker_cpus == expected_worker_cpus:
#       BIND_VERIFY_RESULT="PASS"
#   else:
#       BIND_VERIFY_RESULT="FAIL"
#       BIND_VERIFY_DETAIL="期望 Python:10-19, 实际:xxx; 期望 Worker:6-9, 实际:yyy"

echo ""
echo "验证结果: $BIND_VERIFY_RESULT"
if [ "$BIND_VERIFY_RESULT" = "FAIL" ]; then
    echo "详情: $BIND_VERIFY_DETAIL"
fi

# 步骤 7: 监控训练进度
tail -f /path/to/workdir/train.log
# 或
grep "\[STEP\]" /path/to/workdir/train.log | tail -20

# 步骤 6: 达到指定步数后终止训练（⚠️ 必须使用健壮清理方式）
# 详见 §3.3「健壮进程清理流程」

# 步骤 7: 取回日志到本地
scp user@host:/path/to/workdir/train.log ./local_path/
scp -r user@host:/path/to/workdir/logs/ ./local_path/logs/
```

### 3.3 训练终止策略

| 策略 | 触发条件 | 实现方式 |
|------|----------|----------|
| 步数达标 | 达到目标步数（默认 200） | `grep "[STEP]" log \| wc -l >= 200` → 健壮清理流程 |
| 超时终止 | 超过最大等待时间 | `timeout 7200 bash train.sh` |
| 异常终止 | 训练报错 / loss NaN | `grep -i "error\|nan\|exception" log` → 健壮清理流程 |
| 手动终止 | 用户主动中断 | `Ctrl+C` → 健壮清理流程 |

### 3.4 健壮进程清理流程（⚠️ 强制执行）

> **背景**: 分布式训练 `dist_train.sh 8` 会启动 1 个父 shell + 8 个 Python worker + 可能的 HCCL 通信进程。
> 简单的 `kill $(pgrep -f dist_train)` 只杀父进程，worker 变成孤儿进程继续持有端口，
> 导致下一次训练启动时报 `port 29501 already in use`。

#### 3.4.1 为什么简单 kill 会失败

```
dist_train.sh 8
  ├─ bash dist_train.sh (父进程, PID 12345)
  ├─ python train.py --rank 0 (worker 0, PID 12346) ← 持有 GPU 0 + 端口
  ├─ python train.py --rank 1 (worker 1, PID 12347) ← 持有 GPU 1 + 端口
  ├─ ...
  └─ python train.py --rank 7 (worker 7, PID 12353) ← 持有 GPU 7 + 端口

❌ kill 12345 → 父进程死亡，worker 0-7 变成孤儿进程，端口仍被占用
❌ kill $(pgrep -f dist_train) → 可能只匹配父进程，worker 未清理
❌ kill -SIGINT 12345 → PyTorch 捕获信号执行 graceful shutdown（10-30s），期间端口仍占用
```

#### 3.4.2 健壮的清理流程（5 步）

```bash
# ═══════════════════════════════════════════════════════════
# 健壮进程清理流程 — 每次训练终止后必须执行
# ═══════════════════════════════════════════════════════════

# 步骤 1: 杀死所有相关进程（SIGKILL，立即杀死，不给 graceful shutdown 机会）
# 使用 -9 (SIGKILL) 而非默认 -15 (SIGTERM)，因为 PyTorch 会捕获 SIGTERM 做清理
pkill -9 -f "dist_train" 2>/dev/null
pkill -9 -f "torchrun" 2>/dev/null
pkill -9 -f "python.*train" 2>/dev/null

# 步骤 2: 等待进程死亡
sleep 5

# 步骤 3: 验证进程已死亡，如有残留再次强杀
REMAINING=$(pgrep -f "dist_train|torchrun|python.*train" 2>/dev/null | wc -l)
if [ "$REMAINING" -gt 0 ]; then
    echo "⚠️ 警告: 仍有 $REMAINING 个进程存活，强制杀死..."
    pgrep -f "dist_train|torchrun|python.*train" | xargs kill -9 2>/dev/null
    sleep 3
fi

# 步骤 4: 检查端口是否释放（等待最多 30 秒）
PORT=29501
PORT_RELEASED=false
for i in $(seq 1 10); do
    if ! lsof -i :$PORT > /dev/null 2>&1 && ! ss -tlnp | grep -q ":$PORT "; then
        PORT_RELEASED=true
        echo "✅ 端口 $PORT 已释放"
        break
    fi
    echo "⏳ 等待端口 $PORT 释放... ($i/10)"
    sleep 3
done

# 步骤 5: 如果端口仍被占用，报错并强制清理
if [ "$PORT_RELEASED" = "false" ]; then
    echo "❌ 错误: 端口 $PORT 仍被占用，强制清理..."
    # 找出占用端口的进程并杀死
    lsof -i :$PORT 2>/dev/null | awk 'NR>1{print $2}' | sort -u | xargs kill -9 2>/dev/null
    ss -tlnp | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | xargs kill -9 2>/dev/null
    sleep 5
    # 最终验证
    if lsof -i :$PORT > /dev/null 2>&1 || ss -tlnp | grep -q ":$PORT "; then
        echo "❌ 严重错误: 端口 $PORT 仍被占用，无法启动训练"
        echo "占用端口的进程:"
        lsof -i :$PORT 2>/dev/null
        ss -tlnp | grep ":$PORT "
        exit 1
    fi
    echo "✅ 端口 $PORT 已强制释放"
fi

echo "✅ 进程清理完成，可以启动下一次训练"
```

#### 3.4.3 SSH 远程执行的清理流程

如果训练在远程机器执行，清理流程需要通过 SSH 执行：

```bash
# ═══════════════════════════════════════════════════════════
# SSH 远程健壮进程清理
# ═══════════════════════════════════════════════════════════

# 步骤 1: 远程杀死所有相关进程
ssh {user}@{host} 'pkill -9 -f "dist_train" 2>/dev/null; pkill -9 -f "torchrun" 2>/dev/null; pkill -9 -f "python.*train" 2>/dev/null'

# 步骤 2: 等待
sleep 5

# 步骤 3: 远程验证进程已死亡
REMAINING=$(ssh {user}@{host} 'pgrep -f "dist_train|torchrun|python.*train" 2>/dev/null | wc -l')
if [ "$REMAINING" -gt 0 ]; then
    echo "⚠️ 警告: 远程仍有 $REMAINING 个进程存活"
    ssh {user}@{host} 'pgrep -f "dist_train|torchrun|python.*train" | xargs kill -9 2>/dev/null'
    sleep 3
fi

# 步骤 4: 远程检查端口
PORT=29501
PORT_RELEASED=false
for i in $(seq 1 10); do
    PORT_STATUS=$(ssh {user}@{host} "ss -tlnp 2>/dev/null | grep ':$PORT ' || echo 'FREE'")
    if echo "$PORT_STATUS" | grep -q "FREE"; then
        PORT_RELEASED=true
        echo "✅ 远程端口 $PORT 已释放"
        break
    fi
    echo "⏳ 等待远程端口 $PORT 释放... ($i/10)"
    sleep 3
done

if [ "$PORT_RELEASED" = "false" ]; then
    echo "❌ 远程端口 $PORT 仍被占用，强制清理..."
    ssh {user}@{host} "ss -tlnp | grep ':$PORT ' | grep -oP 'pid=\K[0-9]+' | xargs kill -9 2>/dev/null"
    sleep 5
fi
```

#### 3.4.4 监控脚本中的集成示例

在监控训练步数的循环中，达到目标步数后调用健壮清理流程：

```bash
# 监控循环
while true; do
    STEPS=$(ssh {user}@{host} "grep '\[STEP\]' {log_path} | wc -l" 2>/dev/null)
    [ -z "$STEPS" ] && STEPS=0
    echo "[$(date '+%H:%M:%S')] 当前步数: $STEPS / $TARGET_STEPS"

    if [ "$STEPS" -ge "$TARGET_STEPS" ]; then
        echo "=== 达到目标步数，执行健壮清理 ==="
        # 调用健壮清理流程（见 §3.4.3）
        ssh {user}@{host} 'pkill -9 -f "dist_train" 2>/dev/null; pkill -9 -f "torchrun" 2>/dev/null; pkill -9 -f "python.*train" 2>/dev/null'
        sleep 5
        # 验证
        REMAINING=$(ssh {user}@{host} 'pgrep -f "dist_train|torchrun" 2>/dev/null | wc -l')
        [ "$REMAINING" -gt 0 ] && ssh {user}@{host} 'pgrep -f "dist_train|torchrun" | xargs kill -9 2>/dev/null'
        # 等待端口释放
        for i in $(seq 1 10); do
            PORT_STATUS=$(ssh {user}@{host} "ss -tlnp 2>/dev/null | grep ':29501 ' || echo 'FREE'")
            echo "$PORT_STATUS" | grep -q "FREE" && echo "✅ 端口已释放" && break
            echo "⏳ 等待端口释放... ($i/10)" && sleep 3
        done
        break
    fi

    # 检查进程是否还活着
    PROC=$(ssh {user}@{host} 'pgrep -f "dist_train" 2>/dev/null | head -1')
    [ -z "$PROC" ] && echo "=== 训练进程已退出 ===" && break

    sleep 30
done
```

#### 3.4.5 关键要点总结

| 要点 | 错误做法 | 正确做法 |
|------|---------|---------|
| 信号类型 | `kill` (SIGTERM) → PyTorch 捕获做 graceful shutdown | `kill -9` (SIGKILL) → 立即杀死 |
| 进程范围 | `kill $(pgrep -f dist_train)` → 只杀父进程 | `pkill -9 -f "dist_train\|torchrun\|python.*train"` → 杀全部 |
| 验证死亡 | `sleep 3` 后直接退出 | 检查 `pgrep` 返回值，残留则再次强杀 |
| 端口释放 | 不检查，直接启动下一次 | `ss -tlnp \| grep :29501` 检查端口，等待释放 |
| 超时保护 | 无 | 最多等待 30 秒，超时则强制清理占用端口的进程 |

---

## 四、Phase 4：绑核效果评估

### 4.1 集成 Skill 07 生成对比 Excel

> **⚠️ 关键步骤**: 绑核效果评估必须集成 Skill 07「step数据对比工具」。

```
步骤 4.1.1: 调用 Skill 07 生成 Excel
  python ${SKILL_07_DIR}/scripts/parse_training_log.py \
    <log_before> <log_after> \
    -o <output_dir>/bind_compare_{timestamp}.xlsx \
    -skip 10 -max 190

  参数说明:
    -skip 10: 剔除前 10 步预热数据
    -max 190: 统计 step 11~200 的数据（共 190 步）

步骤 4.1.2: 读取 Excel 汇总统计
  # 从 Excel 汇总统计 Sheet 读取:
  #   - 平均 time (s)
  #   - 平均 data_time (s)
  #   - 平均 memory (MB)
  #   - 记录步数(去预热)
```

### 4.2 绑核效果对比报告

```markdown
# 绑核效果对比报告

> **分析日期**: {date}
> **绑核方案**: {bind_scheme}
> **对比日志**:
>   - 绑核前: {log_before}
>   - 绑核后: {log_after}
> **Step 数据对比 Excel**: {excel_file_path}

## 关键指标对比

| 指标 | 绑核前 | 绑核后 | 变化 | 变化率 |
|------|--------|--------|------|--------|
| 平均 step 耗时 | {before_avg_time:.2f}s | {after_avg_time:.2f}s | {delta_time:+.2f}s | {ratio_time:+.1f}% |
| 平均 data_time | {before_avg_dt:.2f}s | {after_avg_dt:.2f}s | {delta_dt:+.2f}s | {ratio_dt:+.1f}% |
| 平均 memory | {before_avg_mem:.0f}MB | {after_avg_mem:.0f}MB | {delta_mem:+.0f}MB | {ratio_mem:+.1f}% |
| P95 step 耗时 | {before_p95:.2f}s | {after_p95:.2f}s | {delta_p95:+.2f}s | {ratio_p95:+.1f}% |
| 慢步占比 | {before_slow:.1f}% | {after_slow:.1f}% | {delta_slow:+.1f}% | - |

## 绑核配置详情

| 配置项 | 值 |
|--------|-----|
| 预留核心数 | {reserved_cpu_count} |
| NPU 绑核核心数 | {npu_cpu_count} |
| DataLoader 绑核核心数 | {data_worker_cpu_count} |
| Python 绑核核心数 | {python_cpu_count} |
| 每 Rank 总核心数 | {die_cpu_count} |

## 绑核生效验证

> 训练启动后，抽查 local_rank=0 的进程，验证 CPU 亲和性是否与配置一致。

| 进程类型 | PID | 期望绑核范围 | 实际绑核范围 | 验证结果 |
|----------|-----|-------------|-------------|----------|
| Python 主进程 | {py_pid} | {py_expected_cpus} | {py_actual_cpus} | {py_verify_result} |
| DataLoader worker 1 | {w1_pid} | {w1_expected_cpus} | {w1_actual_cpus} | {w1_verify_result} |
| DataLoader worker 2 | {w2_pid} | {w2_expected_cpus} | {w2_actual_cpus} | {w2_verify_result} |

**验证总结**: {bind_verify_summary}

> 检测方法: `taskset -pc <pid>` 查看进程 CPU 亲和性

## 结论

- **绑核是否有效**: {effective}
- **性能提升幅度**: {improvement_pct}%
- **是否有副作用**: {side_effects}
- **下一步建议**: {next_steps}

> 详细逐 step 对比见 Excel: {excel_file_path}
```

---

## 五、Phase 5：迭代优化

### 5.1 自动化迭代优化脚本

> **推荐使用**: 自动化脚本可一键完成多轮迭代优化，自动对比各方案并生成报告。

**脚本位置**: `${SKILL_DIR}/templates/run_binding_optimization.sh`

**使用方法**:

```bash
# 1. 复制脚本到项目根目录
cp ${SKILL_DIR}/templates/run_binding_optimization.sh /path/to/your/project/

# 2. 修改脚本中的项目配置（⚠️ 必须修改）
#    - CODE_PATH: 项目代码路径
#    - TRAIN_CMD: 训练启动命令
#    - BIND_CORE_DIR: 绑核文件目录
#    - DIE_CPU_COUNT: 每 Rank 核心数
#    - DIE_COUNT: NPU 数量

# 3. 运行脚本
cd /path/to/your/project
bash run_binding_optimization.sh

# 4. 查看结果
cat binding_optimization_report/final_report.md
```

**脚本功能**:
- ✅ 自动执行 4 轮迭代优化（共 9-12 个方案）
- ✅ 每个方案训练 100 步，统计 step 11-100 均值
- ✅ 自动清理进程，避免端口冲突
- ✅ 生成完整的对比报告和 CSV 数据
- ✅ 支持自定义训练命令和配置

**输出文件**:
```
binding_optimization_report/
├── results.csv              # 所有方案测试结果（CSV 格式）
├── final_report.md          # 最终优化报告（Markdown）
├── optimization_log.txt     # 详细优化日志
└── train_*.log              # 各方案训练日志
```

**可配置参数**（通过环境变量）:
```bash
export CODE_PATH=/path/to/project           # 项目路径
export TRAIN_CMD="bash tools/train.sh"      # 训练命令
export BIND_CORE_DIR=/path/to/bind_core_opt # 绑核文件目录
export DIE_CPU_COUNT=20                     # 每 Rank 核心数
export DIE_COUNT=16                         # NPU 数量
export TRAIN_STEPS=100                      # 每方案训练步数
export WARMUP_SKIP=10                       # 跳过 warmup 步数
export TRAIN_PORT=29505                     # 训练端口
```

### 5.2 手动迭代对比流程

> 按照 Phase 1「1.3 绑核方案生成」中定义的 4 轮迭代流程执行。
> 每轮只调整一个维度，取最优作为下一轮起点。

```
对每一轮迭代执行:
  1. 根据本轮调整维度，生成 2~3 个候选方案
  2. 对每个候选方案执行:
     a. 修改绑核配置（环境变量）
     b. 确认训练配置为单步打印（log_interval=1）
     c. 重新启动训练（Phase 3），训练 100 步
     d. 取回日志
     e. 提取 step 11~100 均值（跳过前 10 步 warmup，与 Skill 07 一致）
  3. 对比本轮所有候选方案，取 step 均值最优者
  4. 将最优方案作为下一轮的基线
  5. 全部轮次完成后，输出全局最优方案
```

> **关键要求**:
> - **单步打印**: 训练配置必须设置 `log_interval=1`，确保每步都有日志输出
> - **跳过 warmup**: 统计时剔除前 10 步（NPU kernel 编译/预热阶段），只统计 step 11~100
> - **与 Skill 07 对齐**: 使用相同的 `-skip 10` 参数逻辑，确保统计口径一致

### 5.3 迭代汇总报告

```markdown
# 绑核方案迭代优化报告

> **分析日期**: {date}
> **迭代轮次**: {total_rounds}

## 各轮迭代结果

| 轮次 | 调整维度 | 候选方案 | 最优方案 | 最优 step 均值 |
|------|---------|---------|---------|---------------|
| 第 1 轮 | DL ↔ Python | 4:4:6:6 / 4:4:4:8 / 4:4:8:4 | {r1_best} | {r1_time:.2f}s |
| 第 2 轮 | 预留/enqueue | {r2_candidates} | {r2_best} | {r2_time:.2f}s |
| 第 3 轮 | NPU ↓ | {r3_candidates} | {r3_best} | {r3_time:.2f}s |
| 第 4 轮 | NPU ↑ | {r4_candidates} | {r4_best} | {r4_time:.2f}s |

## 全局最优方案

**最优方案**: {best_scheme}

| 指标 | 基线（未绑核） | 最优方案 | 变化率 |
|------|--------------|---------|--------|
| 平均 step 耗时 | {baseline_time:.2f}s | {best_time:.2f}s | {ratio:+.1f}% |
| P95 step 耗时 | {baseline_p95:.2f}s | {best_p95:.2f}s | {p95_ratio:+.1f}% |

## 最优方案推荐

**推荐方案**: {best_scheme}

**推荐理由**:
- 平均 step 耗时最低: {best_time:.2f}s
- 相比基线提升: {improvement_pct}%
- 耗时波动最小: P95 = {best_p95:.2f}s

## 进一步建议

基于验证结果，建议尝试以下绑核方案（需用户确认）：

| 建议方案 | 预留 | NPU | DL | Python | 预期收益 |
|----------|------|-----|-----|--------|----------|
| {suggestion_1} | {s1_reserved} | {s1_npu} | {s1_dl} | {s1_python} | {s1_benefit} |
| {suggestion_2} | {s2_reserved} | {s2_npu} | {s2_dl} | {s2_python} | {s2_benefit} |

是否继续执行建议方案？(y/n)
```

---

## 六、注意事项与最佳实践

### 6.1 权限相关

| 场景 | 处理方式 |
|------|----------|
| 无宿主机 root 权限 | 跳过 enqueue/dequeue 绑核，前 2 核预留不使用，NPU 从第 3 核开始 |
| 有宿主机 root 权限 | 可执行完整 4 段绑核，无需预留核心 |
| ModelArts 环境 | 默认无 root 权限，需确认 |

### 6.2 核分配原则

| 原则 | 说明 |
|------|------|
| Python 主进程 > DataLoader > NPU | Python 是 CPU 资源的主要消费者 |
| NPU 不需要太多核心 | NPU 计算在芯片上执行，CPU 侧主要是调度 |
| DataLoader 核数适中 | 过多挤占 Python 主进程资源 |
| 考虑 NUMA 亲和性 | NPU 绑定到与设备同一 NUMA 节点的核心 |
| membind 必须配合 | 仅绑核不绑内存，仍可能跨 NUMA 访问 |

### 6.3 经验数据

基于实测经验（560T/752T，每 Rank 20 核）：

| 指标 | 未绑核 | 绑核后 | 提升 |
|------|--------|--------|------|
| 1 机单 step 耗时 | 9.3s | 7.5s | -19% |
| 8 机单 step 耗时 | 16.2s | 9.6s | -41% |
| 8 机线性度 | 57% | 78% | +21pp |

推荐核分配比例（无 root 权限）：

```
预留 : NPU : DataLoader : Python = 2 : 4 : 4 : 10
```

---

## 七、Skill 核心参数清单

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `has_root` | `false` | 是否有宿主机 root 权限 |
| `die_cpu_count` | `20` | 每 Rank 可用核心数 |
| `die_count` | `16` | NPU 数量（Rank 数） |
| `reserved_cpu_count` | `2` | 预留核心数（无 root 权限时） |
| `npu_cpu_count` | `4` | NPU 绑核核心数 |
| `data_worker_cpu_count` | `8` | DataLoader 绑核核心数（workers_per_gpu=8，每 worker 1 核） |
| `python_cpu_count` | `10` | Python 绑核核心数 |
| `train_steps` | `200` | 训练步数 |
| `warmup_skip_steps` | `10` | 预热跳过步数 |
| `optimization_mode` | `iterative` | 优化模式：`iterative`（逐轮迭代）或 `static`（静态方案） |
| `base_scheme` | `4:4:6:6` | 迭代优化基准方案（预留:NPU:DL:Python） |

> **说明**: 迭代优化模式下，`base_scheme` 作为第 1 轮起点，后续轮次根据优化维度自动生成候选方案。

---

## 八、输入模板（标准提问模板）

### 模板 A：全流程（Phase 1-5）

```
请帮我执行 CPU 绑核优化，全流程：

## 基本信息
- 训练机型: 560T (昇腾 NPU)
- NPU 数量: 16
- CPU 核心数: 320

## SSH 连接信息
- 地址: user@10.x.x.x
- 端口: 22
- 认证: 密码 xxxxxx

## 启动信息
- 代码路径: /home/user/model_factory/
- 启动脚本: tools/dist_train.sh
- 配置文件: configs/task/model/model.py
- 日志输出路径: /home/user/model_factory/workdir/output/
- 训练步数: 200

## 权限信息
- 宿主机 root 权限: 无（ModelArts 环境）

## 特殊要求
- [如有]: 重点对比方案 b 和方案 d
- [如有]: 之前绑核效果不明显，请尝试调整比例
```

### 模板 B：仅绑核配置（Phase 1-2）

```
请帮我生成 CPU 绑核配置：

## 环境信息
- CPU 核心数: 320
- NPU 数量: 16
- 宿主机 root 权限: 无

## 需求
- 生成绑核环境变量配置
- 生成 worker.py 和 local_elastic_agent.py 的修改代码
- 不需要执行训练验证
```

### 模板 C：仅效果验证（Phase 3-4）

```
请帮我验证绑核效果：

## SSH 连接信息
- 地址: user@10.x.x.x
- 认证: 密码 xxxxxx

## 日志路径
- 绑核前日志: /home/user/logs/before_bind.log
- 绑核后日志: /home/user/logs/after_bind.log

## 绑核配置
- 预留: 2 核
- NPU: 4 核
- DataLoader: 4 核
- Python: 10 核

## 需求
- 对比绑核前后的 step 耗时
- 生成效果对比报告和 Excel
```

---

## 九、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| enqueue/dequeue 绑核脚本 | `templates/bind_wq.sh` | ✅ 已有 | Phase 2 执行 root 权限绑核时 |
| 完整绑核训练启动脚本 | `templates/bind_train.sh` | ✅ 已有 | Phase 2 生成启动脚本时 |
| 绑核对比报告生成脚本 | `templates/bind_compare_report.py` | ✅ 已有 | Phase 4 生成对比报告时 |
| 绑核优化全过程总结 | `reference/cpu-core-binding-optimization-summary.md` | ✅ 已有 | Phase 1 了解绑核原理/经验数据时 |
| **Skill 06** | `skill/06-training-debug-log-framework/` | ✅ 已有 | Phase 2 集成 DEBUG 日志注入时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/log_analysis_skill/` | ✅ 已有 | Phase 4 生成对比 Excel 时 |

---

## 十、独立使用

本 Skill 可独立下载作为绑核优化工具使用。

**下载**: 将整个 `01-cpu-core-binding/` 目录拷贝到任意位置即可。

**核心文件**:
- `templates/bind_wq.sh` — enqueue/dequeue 绑核脚本（需 root 权限）
- `templates/bind_train.sh` — 完整绑核训练启动脚本
- `reference/cpu-core-binding-optimization-summary.md` — 绑核原理和经验数据

**依赖**:
- SSH 访问 NPU 训练环境
- Python 3.6+
- Skill 07（用于效果对比 Excel 生成，可选）
