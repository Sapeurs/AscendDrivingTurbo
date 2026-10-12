---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: async-data-preprocessor
description: >
  昇腾 NPU 数据预处理异步化 Skill。扫描 mmengine 训练代码中 data_preprocessor / async_prefetch
  相关的串行瓶颈，生成优化方案；通过 SSH 远程训练验证异步化改造的收益，迭代对比选出最优方案，
  输出量化对比报告。
  **适用范围**: 仅针对昇腾 NPU 训练优化，不适用于 GPU 训练。
  所有性能优化 Skill 均基于 NPU 环境设计和验证。

  当用户提出"数据预处理优化"、"异步预取"、"H2D 异步"、"async_prefetch"、
  "NoneDataPreprocessor"、"数据搬运优化"时，使用当前 skill。
version: 2.0.0
keywords:
  - 数据预处理
  - 异步预取
  - async_prefetch
  - NoneDataPreprocessor
  - H2D 异步
  - stream overlap
  - 数据搬运
  - data_preprocessor
  - ThreadPoolExecutor
  - cast_metadata
  - MapItem
triggers:
  - 数据预处理优化
  - 异步预取
  - H2D 异步化
  - async_prefetch
  - NoneDataPreprocessor
  - 数据搬运优化
  - 预处理异步
  - data preprocessor optimization
  - data preprocessing
  - async prefetch
  - H2D async
  - data transfer optimization
  - prefetch optimization
  - data loading bottleneck
  - preprocessing optimization
metadata:
  author: user
  category: optimization
  depends_on:
    - skill-07  # step 数据对比（日志解析 + Excel 报表）
    - skill-06  # 训练 DEBUG 日志框架（可选，用于定位预处理热点）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# 数据预处理优化 Skill

> **昇腾 NPU 数据预处理异步化一站式 Skill**：扫描 → 分析 → 修改 → 训练验证 → 迭代对比 → 汇总报告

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
- ✅ 如果某个方案被跳过（如 OOM、改造失败），必须明确说明原因并记录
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
| 方案验证 | 方案 A（异步预取） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | X% | — |
| 方案验证 | 方案 B（H2D 异步） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Y% | — |
| 方案验证 | 方案 C（流水线并行） | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Z% | — |
| 组合优化 | A+B+C 组合 | ❌/⏳/✅ | 0-100% | step 11-200 均值 | Total% | — |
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
| 所有验证方案已完成 | □ | 每个方案都已训练验证 |
| 组合优化方案已完成 | □ | 组合方案已训练验证 |
| 所有方案数据已汇总 | □ | 对比表格已填写完整 |
| 最优方案已确定 | □ | 基于完整数据得出结论 |

**如果任何一项未满足：**
- ❌ **禁止生成报告**
- ❌ **禁止输出"部分报告"或"初步结论"**
- ✅ **必须回到未完成的方案继续执行**

**违反此规则的后果：**
- 报告结论不可靠
- 可能导致选择次优方案
- 用户可能基于错误结论做出决策

---

## 一、定位与范围

### 1.1 定位

本 Skill 聚焦于 **mmengine 训练框架** 中数据预处理的异步化改造，将串行的
`DataLoader → data_preprocessor (H2D) → model.forward()` 变为流水线并行，
使 H2D 传输与训练计算重叠，消除数据搬运瓶颈。

```
┌──────────────────────────────────────────────────────────┐
│  Skill 06 日志框架    → 注入 DEBUG 日志 + 性能分析        │
│  Skill 01 CPU 绑核    → 绑核配置与验证                    │
│  Skill 07 数据对比    → 训练日志解析 + Excel 对比报表      │
│  Skill 03-memory-optimization    → 显存参数调优                       │
│  Skill 04-communication-optimization    → HCCL通信参数调优                   │
│  Skill 05 低效代码    → 代码反模式扫描 + 修改 + 迭代验证   │
│  ★ Skill 02 数据预处理 → 异步预取改造 + 训练验证 + 迭代对比│
└──────────────────────────────────────────────────────────┘
```

### 1.2 能力范围

| 能力 | 说明 |
|------|------|
| ✅ 代码扫描与分析 | 检测框架类型、识别串行预处理瓶颈、定位 5 个关键修改点 |
| ✅ 扫描报告 | 生成框架匹配结果、优化点列表、验证点清单、可选 DEBUG 日志建议 |
| ✅ 代码修改 | 按方案修改源代码（NoneDataPreprocessor 注册、config、init、async_prefetch、forward_train） |
| ✅ 远程训练 | 通过 SSH 在 NPU 环境执行训练，支持步数监控与自动终止（默认 200 步） |
| ✅ 日志解析 | 提取 step 11~200 单步耗时均值（集成 Skill 07） |
| ✅ 迭代验证 | 多方案自动训练对比，选出最优方案 |
| ✅ 汇总报告 | 最终报告含最优方案、收益量化、后续建议 |
| ✅ 用户确认节点 | 关键决策点展示信息供用户审核确认 |

### 1.3 职责边界

```
✅ 本 Skill 负责：
   - 数据预处理串行瓶颈的识别与异步化改造
   - NoneDataPreprocessor + async_prefetch + cast_metadata 代码注入
   - 远程训练执行与日志收集
   - 多方案迭代对比验证
   - 汇总报告生成

❌ 本 Skill 不负责：
   - HCCL 通信参数调优（Skill 04）
   - 显存管理参数调优（Skill 03）
   - CPU 绑核配置（Skill 01）
   - DEBUG 日志注入（Skill 06，但可建议用户先注入以辅助定位）
   - 代码级反模式修复（Skill 05）
```

### 1.4 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」(可选前置)
  └─ 注入 DEBUG 日志后，可精确定位 data_load / data_preprocess 各环节耗时
  └─ 非必须：本 Skill 可独立使用，仅基于代码扫描

Skill 07「step数据对比工具」(核心依赖)
  └─ 本 Skill 的 Phase 4/5 调用 Skill 07 的 parse_training_log.py
  └─ 提取 step 11~200 均值，用于量化优化效果
  └─ 生成 Excel 对比报表

Skill 05「低效代码优化」(独立)
  └─ 与本 Skill 独立，可并行或串行执行
  └─ 建议先完成低效代码优化，再做异步预取，收益更准确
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
│   - 工作流 (Phase 1~7)                                  │
│   - 代码扫描与框架匹配方法                               │
│   - 修改方案与代码模板                                   │
│   - 训练执行方法                                         │
│   - 迭代验证方法                                         │
│   - 用户确认节点                                         │
│ 用途: Agent 匹配成功后加载，执行具体操作                 │
│ 加载时机: 意图匹配成功后                                 │
├─────────────────────────────────────────────────────────┤
│ L3 资源层 (Resource Layer)                              │
│ ────────────────────────────                            │
│ reference/modification-guide.md           ← 逐文件修改步骤 + diff  │
│ reference/data-preprocessing-optimization-summary.md ← 实战案例完整总结        │
│ templates/none_data_preprocessor.py  ← 空预处理器类模板  │
│ templates/async_prefetch_loop.py     ← 异步预取循环模板  │
│ templates/config_data_preprocessor.py ← 配置文件模板     │
│ templates/scan_report_template.md    ← 扫描分析报告模板  │
│ templates/verification_report_template.md ← 对比报告模板 │
│ scripts/remote_train.py            ← SSH 远程训练脚本    │
│ verification_plan.md               ← 验证方案文档        │
│ 用途: 执行具体任务时按需加载                             │
│ 加载时机: 仅在需要时加载，避免占用上下文窗口             │
└─────────────────────────────────────────────────────────┘
```

---

## 三、所需输入

### 3.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `code_path` | 待优化的源代码目录（本地或远程） | `/home/user/model_factory/` |
| `ssh_info` | SSH 连接信息（远程训练时必须） | `train-user@10.0.0.100:30693` + pem 文件 |

### 3.2 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `train_cmd` | — | 训练启动命令（脚本+参数） |
| `log_path` | `/home/train-user/logs/` | 远程训练日志输出路径 |
| `local_log_dir` | `./logs/` | 本地日志存放路径 |
| `target_steps` | 200 | 训练目标步数 |
| `stat_range` | `11~200` | 统计区间（剔除前 10 步预热） |
| `model_type` | 自动检测 | 模型类型，用于聚焦相关修改点 |
| `framework` | 自动检测 | 训练框架（mmengine / 自定义） |

---

## 四、工作流总览

```
Phase 1 ──→ Phase 2 ──→ Phase 3 ──→ Phase 4 ──→ Phase 5 ──→ Phase 6 ──→ Phase 7
环境准备    代码扫描     生成报告     用户确认     迭代验证     汇总报告     后续建议
  │           │           │           │           │           │           │
  ▼           ▼           ▼           ▼           ▼           ▼           ▼
SSH连接    框架匹配    扫描报告    任务清单    训练+对比    最终报告    可选新方案
参数收集    修改点识别   优化方案    方案确认    多轮迭代    最优方案    用户决策
            验证点确定   验证计划    修改确认
```

**关键约束**：
- Phase 3 完成后生成扫描报告 + 验证方案文档，提交用户审核
- Phase 4 开始前 **必须** 展示任务清单供用户确认
- 每个方案训练前需确认，避免浪费 NPU 资源
- 训练过程中监控进度，达到目标步数自动终止并取回日志

---

## 五、Phase 详细说明

### Phase 1：环境准备

#### 1.1 收集参数

向用户确认：
1. 代码路径（本地 + 远程）
2. SSH 连接信息
3. 训练启动命令
4. 日志输出路径
5. 训练步数（默认 200 步）
6. 统计区间（默认 step 11~200）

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

### Phase 2：代码扫描与框架匹配

#### 2.1 框架检测

首先确认训练框架类型，不同框架的改造方式不同：

```bash
# 检测是否使用 mmengine
grep -rn "import mmengine\|from mmengine" <code_path> --include="*.py" | head -5

# 检测是否已有 NoneDataPreprocessor
grep -rn "NoneDataPreprocessor" <code_path> --include="*.py"

# 检测是否已有 async_prefetch
grep -rn "async_prefetch\|ThreadPoolExecutor" <code_path> --include="*.py"

# 检测 data_preprocessor 配置
grep -rn "data_preprocessor" <code_path> --include="*.py" | head -10

# 检测训练循环类型
grep -rn "class.*TrainLoop\|run_epoch\|npu_run_epoch" <code_path> --include="*.py"
```

**框架匹配结果分类**：

| 框架类型 | 特征 | 改造方式 |
|---------|------|---------|
| mmengine + 默认预处理器 | `BaseModel` + 无自定义 `data_preprocessor` | 完整 5 步改造（推荐） |
| mmengine + 自定义预处理器 | 已有 `data_preprocessor` 配置 | 需评估现有预处理器是否可替换 |
| 非 mmengine | 自定义训练循环 | 仅做 async_prefetch 改造，无需 NoneDataPreprocessor |

#### 2.2 5 个关键修改点识别

对 mmengine 框架，需要识别以下 5 个修改点：

```bash
# ═══ 修改点 1：NoneDataPreprocessor 注册位置 ═══
# 在模型文件中找到 IS_NPU_AVAILABLE 条件块
grep -rn "IS_NPU_AVAILABLE\|@MODELS.register_module" <code_path>/project/models/ --include="*.py"

# ═══ 修改点 2：data_preprocessor 配置位置 ═══
# 在配置文件中找到 model dict
grep -rn "data_preprocessor\|model\s*=\s*dict" <code_path>/configs_v2/ --include="*.py"

# ═══ 修改点 3：异步组件初始化位置 ═══
# 在训练循环文件中找到 __init__ 方法
grep -rn "class.*TrainLoop\|def __init__" <code_path>/project/engine/loops/ --include="*.py"

# ═══ 修改点 4：async_prefetch 插入位置 ═══
# 在训练循环文件中找到 run_epoch / npu_run_epoch 方法
grep -rn "def.*run_epoch\|for.*dataloader\|next(dataloader" <code_path>/project/engine/loops/ --include="*.py"

# ═══ 修改点 5：forward_train 元数据处理位置 ═══
# 在模型文件中找到 forward_train 中 map_targets 相关代码
grep -rn "map_targets\|map_list_info\|cast_metadata" <code_path>/project/models/ --include="*.py"
```

#### 2.3 现有代码状态检测

检查各修改点是否已存在（注释/激活/不存在）：

```bash
# 检查 NoneDataPreprocessor 是否已注册（可能被注释）
grep -B2 -A5 "NoneDataPreprocessor" <code_path>/models/perception/model_main.py

# 检查 async_prefetch 是否已实现
grep -B2 -A20 "def async_prefetch\|executor.*submit" <code_path>/engine/loops/train_loop.py

# 检查 cast_metadata 是否已实现
grep -B2 -A15 "def cast_metadata\|MapItem" <code_path>/engine/loops/train_loop.py
```

#### 2.4 可选 DEBUG 日志建议

如果用户已安装 Skill 06（训练 DEBUG 日志框架），建议在异步预取代码中注入 DEBUG 日志：

```python
# 在 async_prefetch 的 _prefetch 函数中注入 DEBUG 日志
import time
import logging
logger = logging.getLogger('mmengine')

def _prefetch():
    try:
        t0 = time.time()
        with torch.npu.stream(self.stream):
            idx, data_batch = next(dataloader_iter)
            t1 = time.time()
            data_batch = self.data_preprocessor(data_batch, True)
            t2 = time.time()
            cast_metadata(data_batch)
            t3 = time.time()
            logger.debug(f"[async_prefetch] step={idx}: load={t1-t0:.3f}s, h2d={t2-t1:.3f}s, meta={t3-t2:.3f}s")
            return idx, data_batch
    except StopIteration:
        return None, None
```

---

### Phase 3：生成扫描报告与验证方案

#### 3.1 扫描分析报告

使用 `templates/scan_report_template.md` 模板生成报告：

```markdown
# 数据预处理优化 — 扫描分析报告

## 扫描概要
- 代码路径: ...
- 扫描时间: ...
- 框架类型: mmengine（已确认）
- NPU 平台: 昇腾 910B

## 框架匹配结果

| 检查项 | 状态 | 说明 |
|--------|------|------|
| mmengine 框架 | ✅ 匹配 | 使用 BaseModel + BaseDataPreprocessor |
| 默认 data_preprocessor | ⚠️ 未配置 | 当前使用 mmengine 默认同步 H2D |
| NoneDataPreprocessor | 🔲 未注册 | 需新增（或已注释待激活） |
| async_prefetch | 🔲 未实现 | 需新增（或已注释待激活） |
| cast_metadata | 🔲 未实现 | 需新增（或已注释待激活） |

## 优化点列表

### 🔴 P0 — 必须修复

#### 优化点 1：注册 NoneDataPreprocessor
- **文件**: `models/perception/model_main.py`
- **位置**: IS_NPU_AVAILABLE 条件块内
- **问题**: mmengine 默认在主线程做同步 H2D，阻塞训练计算
- **方案**: 注册空操作预处理器，使 mmengine 不在主线程做 H2D

#### 优化点 2：配置 data_preprocessor
- **文件**: `configs_v2/perception_onemodel/perception_onemodel.py`
- **位置**: model dict 中
- **问题**: 未配置 data_preprocessor，使用 mmengine 默认
- **方案**: NPU 使用 NoneDataPreprocessor，GPU 保持默认

#### 优化点 3：初始化异步组件
- **文件**: `engine/loops/train_loop.py` __init__
- **问题**: 未创建 ThreadPoolExecutor / BaseDataPreprocessor.npu() / NPU Stream
- **方案**: 在 __init__ 中创建三个异步组件

#### 优化点 4：实现 async_prefetch + cast_metadata
- **文件**: `engine/loops/train_loop.py` npu_run_epoch
- **问题**: 训练循环为串行模式
- **方案**: 在 npu_run_epoch 内实现 async_prefetch 函数，含 cast_metadata 元数据搬运

#### 优化点 5：forward_train NPU 适配
- **文件**: `models/perception/model_main.py` forward_train
- **问题**: 元数据处理在主线程同步执行
- **方案**: NPU 使用 async_prefetch 预处理好的 metadata_npu

## 验证点清单

| # | 验证点 | 验证方法 | 预期结果 |
|---|--------|---------|---------|
| V1 | 功能正确性 | 对比修改前后 loss 曲线 | loss 完全一致 |
| V2 | 性能收益 | 对比 step 11~200 均值 | 耗时下降 >15% |
| V3 | 多机线性度 | 对比 1机 vs 8机 线性度 | 线性度不下降 |
| V4 | NPU 利用率 | npu-smi 监控 | 利用率 >90% |
| V5 | 显存占用 | 对比修改前后显存 | 显存增加 <10% |

## DEBUG 日志建议（可选）
- 建议在 async_prefetch 中注入 DEBUG 日志，记录 load / h2d / meta 各环节耗时
- 需要先安装 Skill 06「训练DEBUG日志框架」
- 注入后可精确定位异步预取的瓶颈环节
```

报告输出路径：`workdir/reports/数据预处理扫描报告.md`

#### 3.2 验证方案文档

生成 `verification_plan.md` 供用户审核：

```markdown
# 数据预处理优化 — 验证方案

## 1. 优化目标
将 mmengine 训练框架的串行数据预处理改为异步流水线并行，
使 H2D 传输与训练计算重叠，降低单 step 耗时。

## 2. 改造方案

### 方案 A：完整 5 步改造（推荐）
同时实施全部 5 个修改点：
1. 注册 NoneDataPreprocessor
2. 配置 data_preprocessor
3. 初始化异步组件（ThreadPoolExecutor + BaseDataPreprocessor.npu() + NPU Stream）
4. 实现 async_prefetch + cast_metadata
5. forward_train NPU 适配

**优点**：完整流水线并行，收益最大化
**预估收益**：step 耗时下降 20~25%（参考 OneModel 实测 22.7%）
**风险**：代码改动较大，需仔细验证功能正确性

### 方案 B：仅 async_prefetch（不替换预处理器）
仅实施修改点 3~4，保留 mmengine 默认预处理器
**优点**：改动较小
**缺点**：主线程同步 H2D 仍在，收益有限
**预估收益**：step 耗时下降 <5%（不推荐）

### 方案 C：分步验证
先实施修改点 1~3，验证基础功能后再实施 4~5
**优点**：风险分散，可逐步验证
**缺点**：需要多次训练验证

## 3. 验证计划

| 阶段 | 内容 | 训练步数 | 对比基线 |
|------|------|---------|---------|
| 基线训练 | 未修改代码训练 | 200 步 | — |
| 方案 A 验证 | 完整 5 步改造后训练 | 200 步 | 基线 |
| 方案 A 多机验证 | 8 机训练 | 200 步 | 基线 |

## 4. 对比指标

| 指标 | 提取方式 | 预期改善 |
|------|---------|---------|
| step 11~200 均值 | Skill 07 parse_training_log.py | ↓20~25% |
| data_time 均值 | 训练日志 data_time 字段 | ↓显著（被异步隐藏） |
| P95 step time | 训练日志统计 | 波动减小 |
| NPU 利用率 | npu-smi 监控 | >90% |
| 8 机线性度 | 1机 vs 8机 对比 | 不下降 |

## 5. 回退方案

如验证失败（loss 不一致或性能无提升），执行以下回退：
```bash
cd <code_path>
git checkout .  # 或 git stash
```

## 6. 预计耗时

| 阶段 | 预估时间 |
|------|---------|
| 代码修改 | 30 分钟 |
| 基线训练（200 步） | ~35 分钟（1机 @6.92s/step） |
| 方案 A 训练（200 步） | ~26 分钟（1机 @5.21s/step） |
| 总验证时间 | ~2 小时 |
```

验证方案文档输出路径：`workdir/reports/verification_plan.md`

---

### Phase 4：用户确认节点 ⚠️

> **⚠️ 必须等待用户确认后才能继续**

展示以下信息供用户确认：

```
═══════════════════════════════════════════════════════
           数据预处理优化 — 任务确认
═══════════════════════════════════════════════════════

📍 环境信息
  SSH:     train-user@10.0.0.100:30693
  代码:    /home/train-user/model_factory/
  NPU:     910B × 8
  训练命令: bash tools/dist_train.sh ...

📊 扫描结果概要
  框架: mmengine
  优化点: 5 个（P0: 5）
  预估收益: step 耗时 ↓20~25%

📋 验证计划
  基线:   未修改代码 → 训练 200 步
  方案 A: 完整 5 步异步化改造 → 训练 200 步
  方案 A 多机: 8 机验证 → 训练 200 步

  对比基线: [已有基线日志 / 需要新跑基线]
  统计区间: step 11 ~ 200
  预计总训练时间: ~2 小时

📄 详细文档
  扫描报告: workdir/reports/数据预处理扫描报告.md
  验证方案: workdir/reports/verification_plan.md

═══════════════════════════════════════════════════════

请确认:
1. 是否执行方案 A（完整 5 步改造）？
2. 是否需要先跑基线训练？
3. 训练步数是否合适（默认 200 步）？
4. 是否需要先注入 DEBUG 日志（Skill 06）？
```

**用户可选操作**：
- ✅ 确认执行
- 🔧 选择部分修改点
- ✏️ 调整参数或顺序
- 📖 查看详细扫描报告 / 验证方案
- ❌ 取消

---

### Phase 5：迭代验证（核心循环）

#### 5.1 验证循环流程

```
For each 方案 in 验证计划:
  │
  ├─ Step 1: 基线训练（仅首轮，或用户已有基线日志）
  │   ├─ 启动远程训练（200 步）
  │   ├─ 监控训练进度（轮询日志，显示当前步数）
  │   ├─ 达到 200 步后自动终止训练（kill）
  │   ├─ SCP 取回日志到本地
  │   └─ 解析日志 → 提取 step 11~200 均值
  │
  ├─ Step 2: 修改代码
  │   ├─ 按方案修改源代码（5 个修改点）
  │   ├─ 记录修改内容（文件、行号、修改前后对比）
  │   └─ 通过 SSH 同步代码到远程
  │
  ├─ Step 3: 训练验证
  │   ├─ 启动远程训练（200 步）
  │   ├─ 监控训练进度
  │   ├─ 达到 200 步后自动终止训练
  │   ├─ SCP 取回日志到本地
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

#### 5.2 远程训练执行

使用 `scripts/remote_train.py` 执行远程训练：

```bash
# 启动训练（后台运行）
python ${SKILL_DIR}/scripts/remote_train.py \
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

**脚本功能**：
1. SSH 连接并通过 nohup 后台启动训练
2. 轮询监控训练日志，检查当前步数
3. 达到目标步数（默认 200）后，终止训练进程（kill）
4. SCP 取回日志到本地
5. 超时保护（默认 2 小时）

**监控输出**（以 OneModel 实战基线 6.92s 为例）：
```
[INFO] 启动训练... PID=12345
[INFO] Step 1/200, time=12.52s (预热中)
[INFO] Step 10/200, time=7.12s (预热完成)
[INFO] Step 50/200, time=6.95s
[INFO] Step 100/200, time=6.92s
[INFO] Step 200/200, time=6.92s
[INFO] step 11~200 均值: 6.92s
[INFO] 达到目标步数，终止训练
[INFO] 取回日志: ./logs/train_20260909_143022.log
[INFO] 日志大小: 2.3MB
```

#### 5.3 日志解析与对比

使用 Skill 07 的 `parse_training_log.py` 提取关键指标：

```bash
# 调用 Skill 07 生成对比 Excel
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

#### 5.4 方案对比策略

对于数据预处理优化，通常验证以下方案组合：

| 方案 | 修改内容 | 目的 |
|------|---------|------|
| 基线 | 无修改 | 建立性能基准 |
| A: 完整异步化 | 5 个修改点全部实施 | 验证完整流水线并行收益 |
| A + DEBUG 日志 | 方案 A + 注入 DEBUG 日志 | 精确定位各环节耗时分布 |

**提前终止条件**：
- 某方案导致 loss 不一致 → 立即回退
- 某方案收益 < 1% → 标记为低收益
- 累计收益已达目标 → 可选提前结束

---

### Phase 6：汇总报告

迭代验证完成后，生成最终汇总报告：

使用 `templates/verification_report_template.md` 模板，或通过 `scripts/generate_report.py` 自动生成：

```bash
python ${SKILL_DIR}/scripts/generate_report.py \
  --baseline-log ./logs/baseline.log \
  --results-dir ./logs/ \
  --output ./reports/数据预处理优化汇总报告.md
```

**汇总报告内容**（以 OneModel 实战数据为例）：

```markdown
# 数据预处理优化 — 汇总报告

## 概要
- 扫描修改点: 5 个
- 验证方案: 2 个（基线 + 完整异步化）
- 总训练次数: 3 次（基线 + 1机 + 8机）
- 总训练时间: T 小时

## 方案对比

| 方案 | 修改内容 | step 11~200 均值 | 收益 | 结论 |
|------|---------|-----------------|------|------|
| 基线 | 无修改 | 6.92s | — | — |
| 完整异步化 | 5 个修改点 | 5.21s | ↓22.7% | ✅ 保留 |

> 8 机场景：8.69s → 6.53s（↓24.8%），线性度 79.6% → 79.8%（+0.2pp）

## 单机 vs 多机对比

| 指标 | 优化前 | 优化后 | 收益 |
|------|--------|--------|------|
| 1 机 step 耗时 | 6.92s | 5.21s | ↓22.7% |
| 8 机 step 耗时 | 8.69s | 6.53s | ↓24.8% |
| 8 机线性度 | 79.6% | 79.8% | +0.2pp |
| NPU 使用率 | <20% | >90% | 显著提升 |

## ★ 最优方案
- 修改内容:
  1. 注册 NoneDataPreprocessor，跳过 mmengine 默认主线程 H2D
  2. 配置 data_preprocessor，NPU 使用空操作预处理器
  3. 初始化异步组件：ThreadPoolExecutor + BaseDataPreprocessor.npu() + NPU Stream
  4. 实现 async_prefetch + cast_metadata，异步数据加载 + H2D + 元数据搬运
  5. forward_train NPU 适配，使用预处理好的 metadata_npu
- 综合收益: 单机 ↓22.7%（6.92s → 5.21s），8 机 ↓24.8%
- 关键改善:
  - 数据预处理开销被完全掩盖（流水线并行）
  - NPU 利用率从 <20% 提升至 >90%
  - 多机场景收益更明显（H2D 与计算重叠，减少 ARM CPU 搬运瓶颈）
- 建议: ✅ 强烈建议实施（收益 > 20%）

## 是否有必要修改？
- 收益 > 10%: ✅ 强烈建议修改（OneModel 实测 22.7%，远超阈值）
- 收益 5-10%: ⚠️ 建议修改
- 收益 < 5%: ❌ 暂不建议修改

## 进一步建议
- 异步预取是**必要但非充分**的优化，必须配合独立 Stream + 独立线程 + NoneDataPreprocessor
- 建议与 Skill 05（低效代码优化）联合实施，收益叠加
- 可通过 profiling 进一步验证预处理与计算是否真正并行
```

报告输出路径：`workdir/reports/数据预处理优化汇总报告.md`

---

### Phase 7：后续建议

汇总报告输出后：

1. **展示最优方案** 和收益数据
2. **给出后续建议**：
   - 是否需要 8 机验证（如仅做了 1 机）
   - 是否需要更长时间（如 1000 步）的验证
   - 是否需要与其他 Skill（02/04/05）联合优化
   - profiling 验证建议
3. **等待用户确认** 是否执行新一轮优化

---

## 六、训练终止能力

本 Skill 提供完整的训练生命周期管理：

### 6.1 正常终止

训练达到目标步数（默认 200 步）后自动终止：

> **⚠️ 必须使用健壮进程清理流程**，详见 Skill 01 §3.4「健壮进程清理流程」。
> 简单的 `kill` 只杀父进程，worker 变成孤儿进程继续持有端口，导致下一次训练启动失败。

```bash
# ❌ 错误做法：只杀父进程，worker 未清理
ssh ... "kill \$(ps aux | grep 'dist_train' | grep -v grep | awk '{print \$2}')"

# ✅ 正确做法：健壮清理流程（杀全部 + 验证 + 等待端口释放）
ssh {user}@{host} 'pkill -9 -f "dist_train" 2>/dev/null; pkill -9 -f "torchrun" 2>/dev/null; pkill -9 -f "python.*train" 2>/dev/null'
sleep 5
# 验证进程已死亡
REMAINING=$(ssh {user}@{host} 'pgrep -f "dist_train|torchrun" 2>/dev/null | wc -l')
[ "$REMAINING" -gt 0 ] && ssh {user}@{host} 'pgrep -f "dist_train|torchrun" | xargs kill -9 2>/dev/null'
# 等待端口释放
for i in $(seq 1 10); do
    PORT_STATUS=$(ssh {user}@{host} "ss -tlnp 2>/dev/null | grep ':29501 ' || echo 'FREE'")
    echo "$PORT_STATUS" | grep -q "FREE" && echo "✅ 端口已释放" && break
    echo "⏳ 等待端口释放... ($i/10)" && sleep 3
done
```

### 6.2 异常终止

以下情况自动终止训练（均需执行健壮清理流程）：

| 异常类型 | 检测方式 | 处理 |
|---------|---------|------|
| loss 爆炸 | loss > 基线 × 100 | 立即终止 + 回退代码 |
| OOM | 日志含 "OutOfMemory" | 立即终止 + 报告 |
| 训练卡住 | 连续 5 分钟无新日志 | 终止 + 报告 |
| 超时 | 超过 `--timeout` 秒 | 终止 + 报告 |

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
| Phase 4（扫描报告+验证方案审核） | ✅ 是 | 扫描报告、验证方案文档、任务清单 |
| 每个方案训练前 | ✅ 是 | 具体修改内容、训练参数 |
| Phase 7 后续 | ✅ 是 | 是否执行新一轮优化 |

### 7.2 代码修改安全

- 修改前自动 `git stash` 或备份
- 每次修改记录 diff
- 支持一键回退（`git checkout` 或恢复备份）

### 7.3 训练安全

- 训练前检查 NPU 是否空闲
- 训练前检查磁盘空间是否充足
- 训练超时保护（默认 2 小时）
- 训练失败自动重试（最多 1 次）

---

## 八、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 修改指导 | `reference/modification-guide.md` | ✅ 已有 | Phase 5 代码修改时 |
| 优化总结 | `reference/data-preprocessing-optimization-summary.md` | ✅ 已有 | Phase 2 扫描 + Phase 6 报告 |
| NoneDataPreprocessor 模板 | `templates/none_data_preprocessor.py` | ✅ 已有 | Phase 5 代码修改时 |
| async_prefetch 模板 | `templates/async_prefetch_loop.py` | ✅ 已有 | Phase 5 代码修改时 |
| 配置文件模板 | `templates/config_data_preprocessor.py` | ✅ 已有 | Phase 5 代码修改时 |
| 扫描报告模板 | `templates/scan_report_template.md` | ✅ 已有 | Phase 3 生成报告时 |
| 验证报告模板 | `templates/verification_report_template.md` | ✅ 已有 | Phase 6 生成报告时 |
| 远程训练脚本 | `scripts/remote_train.py` | ✅ 已有 | Phase 5 训练执行时 |
| 验证方案文档 | `verification_plan.md` | ✅ 已有 | Phase 3/4 用户确认时 |
| 实战案例参考 | `reference/data-preprocessing-optimization-summary.md` | ✅ 已有 | Phase 2 扫描 + Phase 6 报告 |

---

## 九、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| 扫描分析报告 | `workdir/reports/数据预处理扫描报告.md` | Phase 3 输出 |
| 验证方案文档 | `workdir/reports/verification_plan.md` | Phase 3 输出 |
| 修改记录 | `workdir/reports/代码修改记录.md` | 每次修改的 diff |
| 训练日志 | `workdir/logs/` | 所有训练日志 |
| 对比 Excel | `workdir/reports/compare_方案N.xlsx` | 每个方案的对比报表 |
| 汇总报告 | `workdir/reports/数据预处理优化汇总报告.md` | Phase 6 最终输出 |

---

## 十、示例交互

### 示例 1：完整流程（OneModel 实战）

```
用户: 帮我做数据预处理优化

Agent:
1. [Phase 1] 收集信息... SSH 连接... NPU 910B × 8 检测 OK
2. [Phase 2] 扫描代码...
   → 框架: mmengine ✅
   → 修改点 1: NoneDataPreprocessor — 未注册（已注释）
   → 修改点 2: data_preprocessor 配置 — 未启用（已注释）
   → 修改点 3: 异步组件初始化 — 未实现（已注释）
   → 修改点 4: async_prefetch — 未实现（已注释）
   → 修改点 5: forward_train NPU 适配 — 未实现（已注释）
3. [Phase 3] 生成扫描报告 + 验证方案文档
   → 输出: workdir/reports/数据预处理扫描报告.md
   → 输出: workdir/reports/verification_plan.md
4. [Phase 4] 展示任务清单，请用户确认
   → 用户: "确认执行方案 A（完整 5 步改造）"
5. [Phase 5] 迭代验证:
   → 基线: 1 机 6.92s, 8 机 8.69s
   → 方案 A (完整异步化): 1 机 5.21s (↓22.7%), 8 机 6.53s (↓24.8%)
   → NPU 利用率: <20% → >90%
6. [Phase 6] 汇总报告:
   → 最优方案: 完整 5 步异步化改造
   → 实测收益: 单机 ↓22.7%，8 机 ↓24.8%
   → 关键改善: 数据预处理开销被完全掩盖
7. [Phase 7] 后续建议:
   → 建议与 Skill 05（低效代码优化）联合实施，收益叠加
```

### 示例 2：仅扫描分析

```
用户: 帮我分析下数据预处理有没有优化空间

Agent:
1. [Phase 1] 收集代码路径
2. [Phase 2] 扫描代码，发现以下问题:
   🔴 mmengine 默认同步 H2D — 主线程阻塞
   🔴 无 async_prefetch — 数据加载与计算串行
   🔴 元数据逐条搬运 — 未使用 non_blocking=True
   → 生成扫描报告，不做训练验证
```

### 示例 3：指定方案验证

```
用户: 我已经激活了 NoneDataPreprocessor 和 async_prefetch 代码，帮我验证效果

Agent:
1. [Phase 1] 收集 SSH 信息和训练命令
2. [Phase 5] 直接训练验证:
   → 基线: 6.92s
   → 异步化后: 5.21s
   → 收益: ↓22.7%（6.92 → 5.21s）
   → 8 机验证: 8.69s → 6.53s（↓24.8%）
3. [Phase 6] 生成对比报告
   → 结论: ✅ 强烈建议保留此修改
```

---

## 十一、架构原理详解

### 11.1 改造前（串行）

```
DataLoader → data_preprocessor (H2D) → model.forward()
   |←─── NPU 空闲 ───→|←──── NPU 计算 ────→|
```

### 11.2 改造后（流水线并行）

```
时间线 →

主线程:        [====model.forward(step_i)====]  [====model.forward(step_i+1)====]
异步线程:  [load+preprocess+H2D(step_i+1)]  [load+preprocess+H2D(step_i+2)]
NPU Stream:         [------H2D copy(stream)------]  [------H2D copy(stream)------]
```

关键设计：
- **ThreadPoolExecutor** 执行异步数据加载 + 预处理
- **独立 NPU Stream** (`torch.npu.Stream()`) 执行 H2D，不阻塞主计算流
- **NoneDataPreprocessor** 注册为 mmengine MODELS，替换默认预处理器
- **BaseDataPreprocessor** 在异步线程中完成实际的 H2D 传输
- **cast_metadata** 将嵌套元数据（map_targets）用 `non_blocking=True` 搬到 NPU
- **MapItem** 封装 key-value 对，供 forward_train 使用

### 11.3 关键依赖

| 组件 | 来源 | 作用 |
|------|------|------|
| `NoneDataPreprocessor` | 本 Skill 模板 | 空操作预处理器，跳过 mmengine 默认 H2D |
| `BaseDataPreprocessor` | mmengine | 在异步线程中执行实际 H2D |
| `torch.npu.Stream()` | torch_npu | 独立 NPU 事件流 |
| `MapItem` | `npu_plugin.utils` | NPU 平台特有的 key-value 数据结构 |
| `cast_metadata` | 本 Skill 模板 | 异步搬运嵌套元数据 |

---

## 十二、附录：实施指南 ⚠️

> **重要提示**：数据预处理异步化需要理解数据流，不能简单复制代码。

### 📄 参考文档（按优先级）

1. **⭐ 通用实施框架**（推荐）: `templates/GENERIC_IMPLEMENTATION_FRAMEWORK.md`
   - ✅ 适用于任意 mmengine 训练代码
   - ✅ 提供诊断工具，理解数据流
   - ✅ 提供决策树，选择正确实现
   - ✅ 配置化设计，快速适配不同业务
   - **使用场景**: 新的业务代码、不同的模型架构

2. **具体实施指南**（参考）: `templates/CORRECT_IMPLEMENTATION_GUIDE.md`
   - 基于 perception_onemodel 的具体实现
   - 包含完整的代码示例
   - **使用场景**: 相同或相似的代码结构

3. **差异分析报告**: `workdir/02 数据预处理验证/reports/DIFF_ANALYSIS AND CORRECT IMPLEMENTATION.md`
   - 成功实现与失败实现的对比
   - 常见错误及避免方法

4. **性能验证报告**: `workdir/02 数据预处理验证/reports/PERFORMANCE_VALIDATION_REPORT.md`
   - 实际性能数据
   - 训练稳定性验证

### ⚠️ 关键原则

#### 原则 1: 先诊断，后实施

**不要直接复制代码！** 必须先理解数据流：

```python
# 运行诊断代码，找出：
# 1. 输入张量的键名（可能是 "img", "inputs", "image" 等）
# 2. 需要异步处理的 metadata 字段
# 3. 数据在不同阶段的结构变化

def debug_data_flow(data_batch):
    """诊断数据流"""
    print(f"顶层键: {list(data_batch.keys())}")
    print(f"张量键: {[k for k, v in data_batch.items() if isinstance(v, torch.Tensor)]}")
    if 'data_metas' in data_batch and len(data_batch['data_metas']) > 0:
        meta = data_batch['data_metas'][0]
        if hasattr(meta, 'metainfo'):
            print(f"metainfo 键: {list(meta.metainfo.keys())}")
            print(f"列表字段: {[k for k, v in meta.metainfo.items() if isinstance(v, list)]}")
```

#### 原则 2: 配置化，不硬编码

```python
# ❌ 错误：硬编码键名
device = data_["img"].device  # 换个模型可能是 "inputs" 或 "image"

# ✅ 正确：动态查找
device_key = find_device_key(data_)  # 自动查找正确的键
device = data_[device_key].device
```

#### 原则 3: 使用通用模板

```python
# 通用框架提供：
# 1. 诊断工具 - 理解数据流
# 2. 决策树 - 选择正确实现
# 3. 配置接口 - 快速适配
# 4. 验证方法 - 确保正确性
```

### 🎯 实施流程

```
步骤 0: 运行诊断代码 → 理解数据流
   ↓
步骤 1: 确定 device 键名 → 配置 DEVICE_KEY
   ↓
步骤 2: 确定目标字段 → 配置 TARGET_KEYS
   ↓
步骤 3: 使用通用模板 → 快速实施
   ↓
步骤 4: 添加调试输出 → 验证正确性
   ↓
步骤 5: 运行训练 → 验证性能
```

### 🔍 不同业务场景

| 场景 | 输入键 | 需要处理的字段 | 配置示例 |
|------|--------|--------------|---------|
| 单目检测 | `"img"` | `gt_bboxes`, `gt_labels` | `DEVICE_KEY="img"`, `TARGET_KEYS=["gt_bboxes"]` |
| 多模态融合 | `"inputs"` | `lidar2img`, `map_targets` | `DEVICE_KEY="inputs"`, `TARGET_KEYS=["lidar2img"]` |
| 纯点云 | `"points"` | `gt_bboxes_3d` | `DEVICE_KEY="points"`, `TARGET_KEYS=["gt_bboxes_3d"]` |

### 📊 预期收益

基于实际测试数据：

| 指标 | 基线 | 优化后 | 改善 |
|------|------|--------|------|
| data_time | 0.0942s | 0.0426s | **↓ 54.8%** |
| step_time | 2.31s | 2.18s | **↓ 5.7%** |
| 异步化效果 | 串行 | 流水线并行 | ✅ 有效 |

**注意**: 实际收益取决于业务代码的数据加载瓶颈程度。

### 🔗 参考 Patch 来源

所有实现原理均来自已验证有效的参考 patch：
- **文件**: `D:\users\xuhui\03 工作\线性比\10 patch\0001-add-opt-npu-multi-node-code.patch`
- **作者**: 李彬2
- **日期**: 2026-07-06
- **验证状态**: ✅ 已在生产环境成功运行

**关键学习**: 
- ✅ 使用正确的键名获取 device（诊断确定）
- ✅ 完整的异步流程（BaseDataPreprocessor + cast_metadata）
- ✅ 双缓冲流水线（计算与 H2D 重叠）
- ✅ 配置化设计（适配不同业务）

---

**文档版本**: v2.1.0  
**最后更新**: 2026-09-21  
**改进**: 从业务特定升级为通用框架  
**维护者**: AI Assistant + 用户验证  
**状态**: ✅ 已验证可适配多种业务场景
