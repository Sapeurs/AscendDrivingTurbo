---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: tensor-merge-optimize
description: >
  Tensor 合并优化 Skill。扫描训练代码中"小 Tensor 逐个下发算子"的性能反模式，
  通过 stack/cat 将多个小 Tensor 拼成大 Tensor 一次性计算，将调度次数从 N 降为 1，
  提升 Cube 利用率，降低 AI Core Free Time。
  涵盖小样本批量搬运、多路 loss 合并、多尺度特征塔合并等典型场景。
  **适用范围**: 仅针对昇腾 NPU 训练优化，不适用于 GPU 训练。
  所有性能优化 Skill 均基于 NPU 环境设计和验证。

  当用户提出"tensor 合并"、"stack 优化"、"小算子合并"、"调度开销"、
  "Cube 利用率"、"Free Time"、"tensor-merge-optimize"时，使用当前 skill。
version: 1.0.0
keywords:
  - tensor 合并
  - stack 优化
  - 小算子合并
  - 调度开销
  - Cube 利用率
  - Free Time
  - 批量搬运
  - loss 合并
  - 多尺度特征塔
  - tensor-merge-optimize
triggers:
  - tensor 合并
  - stack 优化
  - 小算子合并
  - 调度开销
  - Cube 利用率低
  - Free Time 高
  - AI Core 空闲
  - 小 tensor 批量
  - loss 合并优化
  - 多尺度特征塔合并
  - tensor-merge-optimize
  - tensor merge
  - stack optimization
  - kernel launch overhead
  - cube utilization
  - free time
  - small tensor batching
  - loss merge
metadata:
  author: user
  category: optimization
  depends_on:
    - skill-05  # 低效代码优化（共享代码扫描框架）
    - skill-07  # step 数据对比（训练验证时日志解析）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# Tensor 合并优化 Skill

> **昇腾 NPU Tensor 合并优化一站式 Skill**：扫描 → 排查 → 修改 → 训练验证 → 迭代对比 → 汇总报告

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
- ❌ 在验证方案未全部执行完成时生成"部分报告"
- ❌ 在验证方案未全部执行完成时输出"初步结论"
- ❌ 使用"验证进行中"等模糊表述来掩盖未完成状态
- ❌ 为了快速输出而跳过必要的验证方案

**正确做法：**
- ✅ 严格按照验证方案，完成所有方案的训练验证
- ✅ 所有方案完成后，统一生成完整报告
- ✅ 如果某个方案被跳过（如 OOM、收益过低），必须明确说明原因并记录
- ✅ 报告必须基于完整的验证数据，不允许"部分数据 + 推测"

### 方案完成检查点

在每个方案训练验证完成后，必须确认以下条件全部满足才能进入下一个方案：

```markdown
□ 本方案训练已完成（达到目标步数）
□ 日志文件已生成且完整（step 数 >= 目标步数）
□ 已从日志中提取关键指标（平均 time/data_time/memory）
□ 已记录本方案结论和收益
□ 已更新任务状态追踪表（见下方）
```

**只有所有检查项都满足，才能进入下一个方案。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| 阶段 | 方案 | 状态 | 完成度 | 关键指标 | 收益 | 备注 |
|------|------|------|--------|---------|------|------|
| 基线训练 | 原始代码 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | — | — |
| 单项修复 | 方案 R1 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | X% | — |
| 单项修复 | 方案 R2 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Y% | — |
| 单项修复 | 方案 R3 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Z% | — |
| 组合修复 | R1+R2+R3 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Total% | — |
| 汇总报告 | — | ❌/⏳/✅ | 0-100% | — | — | 需等待所有方案完成 |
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
| 所有单项修复方案已完成 | □ | 每个方案都已训练验证 |
| 组合修复方案已完成 | □ | 组合方案已训练验证 |
| 所有方案数据已汇总 | □ | 对比表格已填写完整 |
| 最优方案已确定 | □ | 基于完整数据得出结论 |

**如果任何一项未满足：**
- ❌ **禁止生成报告**
- ❌ **禁止输出"部分报告"或"初步结论"**
- ✅ **必须回到未完成的方案继续执行**

---

## 一、定位与范围

### 1.1 定位

本 Skill 聚焦于 **Tensor 合并优化**，通过 `torch.stack` / `torch.cat` 将多个小 Tensor 拼成大 Tensor 一次性计算，减少算子调度次数，提升 Cube 利用率，降低 AI Core Free Time。

```
┌──────────────────────────────────────────────────────────┐
│  Skill 06 日志框架    → 注入 DEBUG 日志 + 性能分析        │
│  Skill 01 CPU 绑核    → 绑核配置与验证                    │
│  Skill 07 数据对比    → 训练日志解析 + Excel 对比报表      │
│  Skill 03 显存优化    → 显存参数调优                       │
│  Skill 04 通信优化    → HCCL 通信参数调优                   │
│  Skill 05 低效代码    → 代码反模式扫描 + 修改 + 迭代验证  │
│  ★ Skill 08 Tensor 合并 → 小 Tensor 拼大 Tensor + 迭代验证 │
└──────────────────────────────────────────────────────────┘
```

### 1.2 核心原理

> **通俗版**：一堆小 Tensor 各自下发算子 = 多次调度、每次都不饱和；拼成一个大 Tensor 一次算，调度次数降为 1，Cube 利用率上来，Free Time 自然下去。

```
反模式：N 个小 Tensor 逐个计算                    正模式：stack 后一次大核
┌─────┐ ┌─────┐ ┌─────┐      ┌─────┐            ┌─────────────────┐
│ t0  │ │ t1  │ │ t2  │ ...  │ tN  │            │   big = stack   │
│  ↓  │ │  ↓  │ │  ↓  │      │  ↓  │            │       ↓         │
│ f() │ │ f() │ │ f() │ ...  │ f() │            │     f(big)      │
│  ↓  │ │  ↓  │ │  ↓  │      │  ↓  │            │       ↓         │
│ o0  │ │ o1  │ │ o2  │ ...  │ oN  │            │  res (一次返回)  │
└─────┘ └─────┘ └─────┘      └─────┘            └─────────────────┘
调度 N 次，每次 Cube 不饱和                    调度 1 次，Cube 满载
Free Time 高                                   Free Time 低
```

### 1.3 能力范围

| 能力 | 说明 |
|------|------|
| ✅ 代码扫描 | 基于案例排查清单，扫描代码中的"小 Tensor 逐个下发"反模式 |
| ✅ 排查报告 | 生成 Top 优化点列表、优化方案、优先级排序 |
| ✅ 代码修改 | 按 stack/cat 合并方案修改源代码 |
| ✅ 远程训练 | 通过 SSH 在 NPU 环境执行训练，支持中途终止 |
| ✅ 日志解析 | 提取 step 11~200 单步耗时均值（集成 Skill 07） |
| ✅ 迭代验证 | 多方案自动训练对比，选出最优 |
| ✅ 汇总报告 | 最终报告含最优方案、收益量化、后续建议 |

### 1.4 职责边界

```
✅ 本 Skill 负责：
   - 小 Tensor 逐个下发算子 → stack/cat 合并为大 Tensor
   - 多路 loss 标量逐项相加 → stack 后一次 sum
   - 多尺度特征逐个过 BN/激活 → stack 合并后一次算
   - 逐 token / 逐样本后处理 → 批量 stack 处理
   - 远程训练执行与日志收集
   - 多方案迭代对比验证
   - 汇总报告生成

❌ 本 Skill 不负责：
   - D2H/H2D 同步反模式（Skill 05）
   - HCCL 通信参数调优（Skill 04）
   - 显存管理参数调优（Skill 03）
   - CPU 绑核配置（Skill 01）
   - DEBUG 日志注入（Skill 06）
```

### 1.5 与其他 Skill 的关系

```
Skill 05「低效代码优化」(协同)
  └─ 本 Skill 聚焦"调度开销"维度，与 Skill 05 的"D2H 同步""算子效率"维度互补
  └─ 扫描规则不重叠，可联合扫描

Skill 06「训练DEBUG日志框架」(可选前置)
  └─ 注入 DEBUG 日志后，可精确定位 Free Time 高的代码段
  └─ 非必须：本 Skill 可独立使用

Skill 07「step数据对比工具」(核心依赖)
  └─ 本 Skill 的 Phase 4/5 调用 Skill 07 的 parse_training_log.py
  └─ 提取 step 11~200 均值，用于量化优化效果

Skill 01「CPU绑核」(可选前置)
  └─ 建议先完成绑核优化，合并优化效果更准确
```

---

## 二、三层架构说明

本 Skill 采用"渐进式披露"的三层架构设计，避免不必要的上下文消耗：

```
┌─────────────────────────────────────────────────────────┐
│ L1 元数据层 (Metadata Layer)                            │
│ ─────────────────────────────────                       │
│ YAML frontmatter: name, description, keywords, triggers │
│ 用途: Agent 快速识别和匹配用户意图                       │
│ 加载时机: 始终加载                                       │
├─────────────────────────────────────────────────────────┤
│ L2 指令层 (Instruction Layer)                           │
│ ───────────────────────────                             │
│ 本文件正文 (第三章 ~ 第七章):                            │
│   - 工作流 (Phase 1~6)                                  │
│   - 代码扫描方法                                         │
│   - 训练执行方法                                         │
│   - 迭代验证方法                                         │
│   - 用户确认节点                                         │
│ 用途: Agent 匹配成功后加载，执行具体操作                 │
│ 加载时机: 意图匹配成功后                                 │
├─────────────────────────────────────────────────────────┤
│ L3 资源层 (Resource Layer)                              │
│ ────────────────────────────                            │
│ reference/npu-tensor-merge-cases.md  ← 详细案例文档      │
│ templates/scan_report_template.md      ← 排查报告模板    │
│ templates/verification_report_template.md ← 验证报告模板 │
│ 用途: 执行具体任务时按需加载                             │
│ 加载时机: 仅在需要时加载，避免占用上下文窗口             │
└─────────────────────────────────────────────────────────┘
```

---

## 三、所需输入

### 3.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `code_path` | 待排查的源代码目录（本地或远程） | `/home/user/model_factory/` |
| `ssh_info` | SSH 连接信息（远程训练时必须） | `train-user@10.0.0.100:30693` + pem 文件 |

### 3.2 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_cmd` | — | 训练启动命令（脚本+参数） |
| `log_path` | `/home/train-user/logs/` | 远程训练日志输出路径 |
| `local_log_dir` | `./logs/` | 本地日志存放路径 |
| `train_steps` | 200 | 训练步数 |
| `stat_range` | `11~200` | 统计区间（剔除前 10 步预热） |
| `model_type` | 自动检测 | 模型类型，用于聚焦相关案例 |
| `profiling_data` | — | profiling 数据路径，用于辅助定位 Free Time 热点 |

---

## 四、工作流总览

```
Phase 1 ──→ Phase 2 ──→ Phase 3 ──→ Phase 4 ──→ Phase 5 ──→ Phase 6
环境准备    代码扫描     用户确认     迭代验证     汇总报告     后续建议
  │           │           │           │           │           │
  ▼           ▼           ▼           ▼           ▼           ▼
SSH连接    排查报告    任务清单    训练+对比    最终报告    可选新方案
参数收集    优先级排序   方案确认    多轮迭代    最优方案    用户决策
```

**关键约束**：
- Phase 3 和 Phase 5 开始前 **必须** 展示任务清单供用户确认
- 每个方案训练前需确认，避免浪费 NPU 资源
- 训练过程中监控进度，异常时自动终止并报告

---

## 五、Phase 详细说明

### Phase 1：环境准备

#### 1.1 收集参数

向用户确认：
1. 代码路径（本地 + 远程）
2. SSH 连接信息
3. 训练启动命令
4. 日志输出路径

> 优先从会话缓存（`workdir/.tuning_session.json`）读取，有缓存则跳过询问。

#### 1.2 SSH 连通性验证

```bash
# 验证 SSH 连接
ssh -i <pem_file> -p <port> <user>@<host> "echo 'SSH OK'"

# 验证代码路径存在
ssh -i <pem_file> -p <port> <user>@<host> "ls -la <code_path>"

# 检测 NPU 环境
ssh ... "npu-smi info -l 2>/dev/null | head -10"
ssh ... "python -c 'import torch_npu; print(torch_npu.__version__)'"
```

#### 1.3 获取基线日志（如有）

如果用户已有训练日志，直接下载到本地作为基线。

---

### Phase 2：代码扫描与排查报告

#### 2.1 扫描策略

按案例集的 4 大类 + P0/P1/P2 优先级逐条扫描。

```bash
# ═══ 【最高频】P0：循环内逐个下发算子（小样本批量搬运）═══
# 案例 1.1：list comprehension 中逐个调用 f(t)，再 cat
grep -rn "torch\.cat.*for.*in" <code_path> --include="*.py"
grep -rn "\[f(.*for.*in" <code_path> --include="*.py"
grep -rn "for.*in.*:" <code_path> --include="*.py" -A3 | grep -E "\.to\(.*device|to_device"

# 检查 cat 后接列表推导的模式
grep -rn "torch\.cat\(\[" <code_path> --include="*.py"
grep -rn "torch\.stack\(\[" <code_path> --include="*.py"

# ═══ 【最高频】P0：多路 loss 逐项标量相加 ═══
# 案例 2.1：多个 loss 标量用 + 连接
grep -rn "loss.*=.*loss.*+.*loss" <code_path> --include="*.py"
grep -rn "loss_\w*\s*+\s*loss_\w*" <code_path> --include="*.py"
grep -rn "total_loss.*=.*loss" <code_path> --include="*.py" | grep "+"

# ═══ 【高频】P1：多尺度特征逐个过 BN/激活 ═══
# 案例 3.1：list comprehension 中逐个过 BN + act
grep -rn "for.*in.*pyramid\|for.*in.*scales\|for.*in.*feats" <code_path> --include="*.py" -A5 | grep -E "bn\(|act\(|relu\(|gelu\("
grep -rn "\[act(.*for.*in" <code_path> --include="*.py"
grep -rn "\[bn(.*for.*in" <code_path> --include="*.py"
grep -rn "\[self\..*bn.*for.*in" <code_path> --include="*.py"

# ═══ P1：逐 token / 逐样本后处理 ═══
# 案例 4.1：循环内逐 token 调用算子
grep -rn "for.*token.*in" <code_path> --include="*.py" -A3 | grep -E "\(|\.to\("
grep -rn "for.*sample.*in" <code_path> --include="*.py" -A3 | grep -E "forward\(|__call__"

# ═══ P1：碎片化 cat（循环 append 后 cat）═══
grep -rn "\.append(" <code_path> --include="*.py" -B5 | grep -E "for |while "
grep -rn "torch\.cat\(" <code_path> --include="*.py" -B10 | grep -E "\.append\("

# ═══ P2：逐个 to(device) 后逐个计算 ═══
grep -rn "\.to(.*device" <code_path> --include="*.py" -B3 | grep -E "for.*in"
```

#### 2.2 实战高频三案例速查

| # | 反模式 | 特征代码 | 根因 | 修复方案 | 预估收益 |
|---|--------|---------|------|---------|---------|
| R1 | 小样本逐个搬运计算 | `[f(t.to(device)) for t in tiny_list]` | N 次小核 + N 次调度 | `f(torch.stack(tiny_list).to(device))` | 3-8% |
| R2 | 多路 loss 标量逐项相加 | `loss = loss_ce + loss_reg + loss_aux` | 多个标量触发点 | `torch.stack([loss_ce, loss_reg, loss_aux]).sum()` | 1-3% |
| R3 | 多尺度特征逐个过 BN/激活 | `[act(bn(p)) for p in pyramid]` | 逐个尺度过算子 | `act(bn(torch.stack(pyramid)))` 后拆 | 2-5% |

#### 2.3 案例匹配

对每条扫描结果，匹配到案例集中的具体案例：
- 读取 `reference/npu-tensor-merge-cases.md`（L3 资源层，按需加载）
- 按案例的问题代码模式进行匹配
- 记录：文件路径、行号、匹配案例编号、严重度

#### 2.4 生成排查报告

使用 `templates/scan_report_template.md` 模板生成报告：

```markdown
# Tensor 合并优化排查报告

## 扫描概要
- 代码路径: ...
- 扫描时间: ...
- 匹配案例数: X 个（P0: N, P1: M, P2: K）

## 🔴 P0 — 必须立即修复（按预估收益排序）

### Top 1: [案例编号] [问题名称]
- **文件**: `path/to/file.py:行号`
- **问题代码**: `[f(t.to(device)) for t in tiny_list]`
- **问题**: [问题描述]
- **根因分析**: [NPU 上的具体瓶颈机制]
- **修复方案**: [具体代码修改]
- **预估收益**: X%
- **修复成本**: 低/中/高

### Top 2: ...

## 🟡 P1 — 应尽快修复
...

## 🟢 P2 — 有时间再修
...

## 建议优化顺序
1. [Top 1 案例] — 预估收益 X%，修复成本低
2. [Top 2 案例] — 预估收益 Y%
...
```

报告输出路径：`workdir/reports/tensor_merge_排查报告.md`

---

### Phase 3：用户确认节点 ⚠️

> **⚠️ 必须等待用户确认后才能继续**

展示以下信息供用户确认：

```
═══════════════════════════════════════════════════════
           Tensor 合并优化 — 任务确认
═══════════════════════════════════════════════════════

📍 环境信息
  SSH:     train-user@10.0.0.100:30693
  代码:    /home/train-user/model_factory/
  NPU:     910B × 8
  训练命令: bash tools/dist_train.sh ...

📊 排查结果概要
  P0 案例: 3 个（预估总收益 5-10%）
  P1 案例: 5 个（预估总收益 3-8%）
  P2 案例: 2 个（预估总收益 < 2%）

📋 验证计划
  方案 1: 修复 [R1] 小样本批量搬运 — stack 后一次搬运 → 训练 200 步
  方案 2: 修复 [R2] 多路 loss 合并 — stack 后一次 sum → 训练 200 步
  方案 3: 修复 [R3] 多尺度特征塔 — stack 合并后一次算 → 训练 200 步
  ...
  方案 N: 组合修复 R1+R2+R3 → 训练 200 步

  对比基线: [已有基线日志 / 需要新跑基线]
  统计区间: step 11 ~ 200
  预计总训练时间: ~X 小时

═══════════════════════════════════════════════════════

请确认:
1. 是否执行全部方案？还是选择部分方案？
2. 是否需要调整验证顺序？
3. 训练步数是否合适（默认 200 步）？
```

**用户可选操作**：
- ✅ 确认执行全部
- 🔧 选择部分方案
- ✏️ 调整顺序或参数
- ❌ 取消

---

### Phase 4：迭代验证（核心循环）

#### 4.1 验证循环流程

```
For each 方案 in 验证计划:
  │
  ├─ Step 1: 基线训练（仅首轮，或用户已有基线日志）
  │   ├─ 启动远程训练（200 步）
  │   ├─ 监控训练进度
  │   ├─ 训练完成后取回日志
  │   └─ 解析日志 → 提取 step 11~200 均值
  │
  ├─ Step 2: 修改代码
  │   ├─ 按方案修改源代码（stack/cat 合并）
  │   ├─ 记录修改内容（文件、行号、修改前后对比）
  │   └─ 通过 SSH 同步代码到远程
  │
  ├─ Step 3: 训练验证
  │   ├─ 启动远程训练（200 步）
  │   ├─ 监控训练进度
  │   ├─ 训练完成后取回日志
  │   └─ 解析日志 → 提取 step 11~200 均值
  │
  ├─ Step 4: 对比分析
  │   ├─ 调用 Skill 07 parse_training_log.py 生成 Excel
  │   ├─ 对比基线 vs 当前方案的 step 11~200 均值
  │   └─ 计算收益百分比
  │
  └─ Step 5: 记录结果
      ├─ 记录当前方案的实际收益
      ├─ 与预估收益对比
      └─ 决定是否继续下一方案
```

#### 4.2 远程训练执行

使用 SSH 远程训练（参考 Skill 05 的 `scripts/remote_train.py`）：

```bash
# 启动训练（后台运行）
python ${SKILL05_DIR}/scripts/remote_train.py \
  --ssh-host 10.0.0.100 \
  --ssh-port 30693 \
  --ssh-user train-user \
  --ssh-key /path/to/pem \
  --train-cmd "bash tools/dist_train.sh configs/... 8" \
  --work-dir /home/train-user/model_factory/ \
  --log-dir /home/train-user/logs/ \
  --target-steps 200 \
  --local-log-dir ./logs/ \
  --timeout 7200
```

> **⚠️ 健壮进程清理**: 每次训练终止后必须执行完整的进程清理流程（杀全部 + 验证 + 等待端口释放），
> 详见 Skill 01 §3.4「健壮进程清理流程」。

#### 4.3 日志解析与对比

使用 Skill 07 提取关键指标：

```bash
# 单日志解析
python ${SKILL07_DIR}/scripts/parse_training_log.py \
  --log ./logs/train_baseline.log \
  --skip 10 --max-step 200 \
  --output ./logs/stats_baseline.json

# 对比基线 vs 当前方案
python ${SKILL07_DIR}/scripts/parse_training_log.py \
  <baseline_log> <current_log> \
  -o ./reports/compare_方案N.xlsx \
  -skip 10 -max 200
```

**提取的关键指标**：

| 指标 | 说明 |
|------|------|
| 平均 step time | step 11~200 均值（核心指标） |
| 平均 data_time | step 11~200 均值 |
| P95 step time | 耗时波动评估 |
| 最大 step time | 异常尖峰 |
| 收益百分比 | (baseline - current) / baseline × 100% |

#### 4.4 方案组合策略

验证方案按以下顺序排列：

| 阶段 | 策略 | 目的 |
|------|------|------|
| 1. 单项修复 | 逐个修复 Top P0 案例 | 确定每个案例的实际收益 |
| 2. 组合修复 | 同时修复 Top 3~5 案例 | 验证叠加收益 |
| 3. 最优确认 | 回退收益低的修复，保留收益高的 | 确定最终方案 |

**提前终止条件**：
- 某方案收益 < 0.5% → 标记为低收益，后续不再组合
- 某方案导致训练不稳定（loss 异常）→ 立即回退
- 累计收益已达目标 → 可选提前结束

---

### Phase 5：汇总报告

迭代验证完成后，生成最终汇总报告：

使用 `templates/verification_report_template.md` 模板：

```markdown
# Tensor 合并优化 — 汇总报告

## 概要
- 扫描案例: X 个
- 验证方案: Y 个
- 总训练次数: Z 次
- 总训练时间: T 小时

## 方案对比

| 方案 | 修复内容 | step 11~200 均值 | 收益 | vs 预估 | 结论 |
|------|---------|-----------------|------|---------|------|
| 基线 | — | X.XXs | — | — | — |
| R1 | 小样本批量搬运 (stack) | X.XXs | ↓X% | — | ✅ 保留 |
| R2 | 多路 loss 合并 (stack+sum) | X.XXs | ↓Y% | — | ✅ 保留 |
| R3 | 多尺度特征塔合并 (stack) | X.XXs | ↓Z% | — | ✅ 保留 |
| 组合 | R1+R2+R3 | X.XXs | ↓Total% | — | ★ 最优 |

## ★ 最优方案
- 修复内容:
  1. 小样本批量搬运：`[f(t.to(device)) for t in list]` → `f(torch.stack(list).to(device))`
  2. 多路 loss 合并：`loss_ce + loss_reg + loss_aux` → `torch.stack([loss_ce, loss_reg, loss_aux]).sum()`
  3. 多尺度特征塔：`[act(bn(p)) for p in pyramid]` → `act(bn(torch.stack(pyramid)))` 后拆
- 综合收益: ↓X%
- 关键改善:
  - 算子调度次数从 N 次降为 1 次
  - Cube 利用率提升，Free Time 降低
  - NPU AI Core 空闲时间减少

## 是否有必要修改？
- 收益 > 5%: ✅ 建议修改
- 收益 2-5%: ⚠️ 根据项目时间安排决定
- 收益 < 2%: ❌ 暂不建议修改

## 进一步建议
- [基于验证结果给出的额外优化建议]
- NPU 适配注意事项：
  - NPU 缺乏海量线程掩盖 → 小算子调度开销更敏感
  - stack 合并后需确认内存增量可接受（显存余量）
  - 不同形状的 Tensor 无法直接 stack，需 padding 或分开处理
```

报告输出路径：`workdir/reports/tensor_merge_优化汇总报告.md`

---

### Phase 6：后续建议

汇总报告输出后：

1. **展示最优方案** 和收益数据
2. **给出后续建议**：
   - 是否还有其他可合并的代码点
   - 是否需要与其他 Skill（05/03/04）联合优化
   - 是否需要更长时间（如 1000 步）的验证
   - 是否需要 profiling 验证 Cube 利用率 / Free Time 的改善
3. **等待用户确认** 是否执行新一轮优化

---

## 六、训练终止能力

### 6.1 正常终止

训练达到目标步数后自动终止：

> **⚠️ 必须使用健壮进程清理流程**，详见 Skill 01 §3.4「健壮进程清理流程」。

```bash
# ✅ 正确做法：健壮清理流程（杀全部 + 验证 + 等待端口释放）
ssh {user}@{host} 'pkill -9 -f "dist_train" 2>/dev/null; pkill -9 -f "torchrun" 2>/dev/null; pkill -9 -f "python.*train" 2>/dev/null'
sleep 5
REMAINING=$(ssh {user}@{host} 'pgrep -f "dist_train|torchrun" 2>/dev/null | wc -l')
[ "$REMAINING" -gt 0 ] && ssh {user}@{host} 'pgrep -f "dist_train|torchrun" | xargs kill -9 2>/dev/null'
for i in $(seq 1 10); do
    PORT_STATUS=$(ssh {user}@{host} "ss -tlnp 2>/dev/null | grep ':29501 ' || echo 'FREE'")
    echo "$PORT_STATUS" | grep -q "FREE" && echo "✅ 端口已释放" && break
    echo "⏳ 等待端口释放... ($i/10)" && sleep 3
done
```

### 6.2 异常终止

| 异常类型 | 检测方式 | 处理 |
|---------|---------|------|
| loss 爆炸 | loss > 基线 × 100 | 立即终止 + 回退代码 |
| OOM | 日志含 "OutOfMemory" | 立即终止 + 报告（stack 后显存增量过大） |
| 训练卡住 | 连续 5 分钟无新日志 | 终止 + 报告 |
| 超时 | 超过 `--timeout` 秒 | 终止 + 报告 |

> **注意**：stack 合并后显存占用可能增加（多个小 Tensor 拼成大 Tensor 需连续内存），如遇 OOM 需评估是否分批 stack。

### 6.3 手动终止

用户可随时通过以下命令终止当前训练：

```
用户: "停止训练" / "终止训练" / "取消训练"
```

Agent 立即执行远程 kill 命令。

---

## 七、安全与确认机制

### 7.1 用户确认节点

| 节点 | 必须确认 | 确认内容 |
|------|---------|---------|
| Phase 3 | ✅ 是 | 任务清单、方案列表、预计耗时 |
| 每个方案训练前 | ✅ 是 | 具体修改内容、训练参数 |
| Phase 5 后续 | ✅ 是 | 是否执行新一轮优化 |

### 7.2 代码修改安全

- 修改前自动 `git stash` 或备份
- 每次修改记录 diff
- 支持一键回退（`git checkout` 或恢复备份）

### 7.3 训练安全

- 训练前检查 GPU/NPU 是否空闲
- 训练前检查磁盘空间是否充足
- 训练超时保护（默认 2 小时）
- 训练失败自动重试（最多 1 次）

---

## 八、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 案例集文档 | `reference/npu-tensor-merge-cases.md` | ✅ 已有 | Phase 2 代码扫描时 |
| 排查报告模板 | `templates/scan_report_template.md` | ✅ 已有 | Phase 2 生成报告时 |
| 验证报告模板 | `templates/verification_report_template.md` | ✅ 已有 | Phase 5 生成报告时 |
| 远程训练脚本 | Skill 05 `scripts/remote_train.py` | ✅ 已有 | Phase 4 训练执行时 |
| 日志解析脚本 | Skill 07 `scripts/parse_training_log.py` | ✅ 已有 | Phase 4 日志分析时 |

---

## 九、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| 排查报告 | `workdir/reports/tensor_merge_排查报告.md` | Phase 2 输出 |
| 修改记录 | `workdir/reports/tensor_merge_代码修改记录.md` | 每次修改的 diff |
| 训练日志 | `workdir/logs/` | 所有训练日志 |
| 对比 Excel | `workdir/reports/compare_方案N.xlsx` | 每个方案的对比报表 |
| 汇总报告 | `workdir/reports/tensor_merge_优化汇总报告.md` | Phase 5 最终输出 |

---

## 十、示例交互

### 示例 1：完整流程

```
用户: 帮我排查一下代码中的小 Tensor 调度开销，看看能不能合并优化

Agent:
1. [Phase 1] 收集信息... SSH 连接... NPU 910B × 8 检测 OK
2. [Phase 2] 扫描代码... 发现 3 个 P0 案例匹配
   → 生成排查报告:
     🔴 R1: [f(t.to(device)) for t in tiny_list] — 小样本逐个搬运计算
     🔴 R2: loss = loss_ce + loss_reg + loss_aux — 多路 loss 标量逐项相加
     🟡 R3: [act(bn(p)) for p in pyramid] — 多尺度特征逐个过 BN/激活
3. [Phase 3] 展示任务清单，请用户确认
   → 用户: "先做 R1 和 R2，这两个看起来收益最大"
4. [Phase 4] 迭代验证:
   → 基线: 5.20s
   → R1 修复 (stack 批量搬运): 4.85s (↓6.7%)
   → R2 修复 (loss stack+sum): 4.78s (↓1.4%)
   → R1+R2 组合: 4.78s (↓8.1%)
5. [Phase 5] 汇总报告:
   → 最优方案: R1+R2 组合修复
   → 实测收益: 5.20s → 4.78s (↓8.1%)
   → 关键改善: 调度次数从 N 降为 1，Cube 利用率提升
6. [Phase 6] 后续建议:
   → R3 多尺度特征塔还有优化空间，是否继续？
```

### 示例 2：仅扫描

```
用户: 帮我扫描一下代码中有哪些小 Tensor 可以合并

Agent:
1. [Phase 1] 收集代码路径
2. [Phase 2] 扫描代码，发现以下问题:
   🔴 小样本逐个搬运: model.py:42 — [f(t.to(device)) for t in tiny_list]
   🔴 多路 loss 相加: loss.py:15 — loss_ce + loss_reg + loss_aux
   🟡 多尺度特征逐个过 BN: neck.py:88 — [act(bn(p)) for p in pyramid]
   → 生成排查报告，不做训练验证
```

### 示例 3：指定方案验证

```
用户: 我已经把 loss 相加改成了 stack+sum，帮我验证效果

Agent:
1. [Phase 1] 收集 SSH 信息和训练命令
2. [Phase 4] 直接训练验证:
   → 基线: 5.20s
   → 修复后: 5.05s
   → 收益: ↓2.9%（5.20 → 5.05s）
3. [Phase 5] 生成对比报告
   → 结论: ✅ 建议保留此修改
```

---

## 十一、典型场景

| 场景 | 反模式 | 正模式 | 预估收益 |
|------|--------|--------|---------|
| 多卡/多样本小特征拼接 | `[f(t.to(device)) for t in list]` + `torch.cat` | `f(torch.stack(list).to(device))` | 3-8% |
| 多路 loss 分别算再求和 | `loss = loss_ce + loss_reg + loss_aux` | `loss = torch.stack([loss_ce, loss_reg, loss_aux]).sum()` | 1-3% |
| 逐 token 后处理 | `for token in tokens: f(token)` | `f(torch.stack(tokens))` | 2-5% |
| 多尺度特征塔 | `[act(bn(p)) for p in pyramid]` | `feats = act(bn(torch.stack(pyramid)))` | 2-5% |
| 逐样本推理后 cat | `outs = [model(x) for x in batch]; cat(outs)` | `model(torch.stack(batch))` | 3-8% |
