---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "训练性能定界定位日志框架"
description: |
  面向 CV 大模型训练（mmengine/MMDetection3D 体系，昇腾 NPU / NVIDIA GPU 环境）的性能诊断 Skill。
  独立的基础 Skill，可在任何训练工程中注入 DEBUG 日志并分析性能瓶颈，无需依赖其他 Skill。

  **核心理念 — 三层日志体系（v3.0 全面 hook/monkey-patch，零侵入）**:
    - L1 框架层：monkey-patch PyTorch/mmengine 框架代码，零业务侵入
    - L2 业务层：monkey-patch Dataset/Compose，追踪 pipeline 耗时
    - L3 Head 层：register_forward_hook，定位各 head 训练耗时
    - 三层独立可控，通过 DEBUG_LOG_LEVEL 配置选择 L1/L2/L3

  **v3.0 关键改进**:
    - 零侵入: 原代码 0 修改，仅需 import inject_debug_hooks.py
    - 注入优先级: register_forward_hook > monkey-patch > 侵入式修改
    - 统一入口: inject_debug_hooks.py 按级别自动注入
    - 可回滚: 所有 patch 保存原始引用，支持 rollback()

  覆盖四个阶段：
    Phase 1 - 提取通用 DEBUG 日志代码，合入新工程
    Phase 2 - 基于用户新工程代码适配并注入 DEBUG 日志
    Phase 3 - SSH 连接 NPU 环境，执行训练至指定步数，取回日志
    Phase 4 - 基于训练日志进行性能瓶颈分析，生成各阶段报告和最终诊断报告（可选集成 Skill 07 生成 Excel）

  **适用范围**: 昇腾 NPU 和 NVIDIA GPU 训练均可使用。
  所有性能诊断 Skill 均基于 NPU/GPU 环境设计和验证。

  其他 Skill 可基于本 Skill 扩展：
    - Skill 01「CPU绑核」在 Phase 2 中集成 DEBUG 日志注入
    - Skill 07「step数据对比工具」在 Phase 4 中被调用生成对比 Excel
keywords:
  - 训练性能
  - 性能定界
  - 性能定位
  - DEBUG日志
  - 三层日志
  - Head计时
  - 性能定界定位
  - mmengine
  - NPU
  - 昇腾
  - GPU
  - DataLoader
  - Worker
  - forward
  - backward
  - head
  - DDP
  - 数据加载
  - 队列监控
  - 性能诊断
  - 日志分析
  - 报告生成
  - monkey-patch
  - register_forward_hook
  - 低侵入
triggers:
  - 训练性能
  - 性能分析
  - 性能优化
  - 加日志
  - DEBUG日志
  - 埋点
  - 性能埋点
  - 数据加载慢
  - worker慢
  - forward慢
  - backward慢
  - head慢
  - NPU训练
  - 昇腾训练
  - GPU训练
  - 训练定界
  - 训练定位
  - 训练日志分析
  - 瓶颈定位
  - 训练DEBUG日志框架
  - 三层日志
  - Head计时
  - training performance
  - performance analysis
  - performance optimization
  - debug logging
  - instrumentation
  - profiling
  - slow data loading
  - slow worker
  - slow forward
  - slow backward
  - slow head
  - bottleneck localization
  - training log analysis
  - training profiling
  - performance debugging
  - three-layer logging
  - head timing
version: "3.0.0"
author: "Performance Engineering Team"
last_updated: "2026-09-21"
compatibility:
  frameworks:
    - mmengine >= 0.7.0
    - MMDetection3D
    - PyTorch >= 2.0
  hardware:
    - Huawei Ascend NPU (560T / 752T / 910B)
    - NVIDIA GPU (A100 / H100)
  python: ">= 3.8"
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# 训练性能定界定位日志框架 — 操作手册

> **Skill 版本**: 3.0.0
> **适用场景**: CV 大模型（BEV 感知、3D 目标检测、车道线检测等多任务训练）
> **核心能力**: 三层日志注入 → 远程训练执行 → 性能瓶颈分析 → 代码优化迭代

> **定位**: **独立的基础 Skill**。可在任何 mmengine/PyTorch 训练工程中直接注入 DEBUG 日志、
> 分析性能瓶颈、输出诊断报告。无需依赖其他 Skill 即可完整运行。
>
> **三层日志体系（由粗到细，逐层下钻）**:
> - **L1 框架层**: monkey-patch PyTorch/mmengine 框架代码，零业务侵入
> - **L2 业务层**: monkey-patch Dataset/Compose，追踪 pipeline 各 transform 耗时
> - **L3 Head 层**: register_forward_hook，定位各 head 训练耗时
>
> **v3.0 核心改进 — 全面 hook/monkey-patch 注入**:
> - **零侵入**: 原代码 **0 修改**，仅需在入口 import `inject_debug_hooks.py`
> - **注入优先级**: `register_forward_hook > monkey-patch > 侵入式修改`
> - **统一入口**: `inject_debug_hooks.py` 按 DEBUG_LOG_LEVEL 分级注入
> - **可回滚**: 所有 patch 均保存原始引用，支持 rollback() 恢复
>
> 其他 Skill 可基于本 Skill 扩展能力：
> - **Skill 01「CPU绑核」** — 在绑核优化流程中集成 DEBUG 日志注入，用于分析绑核效果
> - **Skill 07「step数据对比工具」** — 在 Phase 4 中被调用，生成 step 数据对比 Excel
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

## 〇、Skill 总体流程

```
┌──────────────────────────────────────────────────────────────────────┐
│                   训练DEBUG日志框架 — 四阶段流程                      │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Phase 1: 提取通用 DEBUG 日志代码                                       │
│    └─ 从模板库或当前工程提取可复用的日志代码片段                            │
│    └─ 输出: 日志代码模板集合（按注入点分类）                                │
│                              ↓                                       │
│  Phase 2: 适配新工程 & 注入 DEBUG 日志                                   │
│    └─ 分析用户工程代码结构（训练循环、数据集、模型定义）                      │
│    └─ 将通用日志代码适配注入到用户工程中                                    │
│    └─ 输出: 修改后的代码文件 + 变更说明文档                                 │
│                              ↓                                       │
│  Phase 3: SSH 远程训练执行                                              │
│    └─ 连接用户 NPU/GPU 环境                                            │
│    └─ 启动训练至指定步数（默认 200 步）                                    │
│    └─ 终止训练，取回训练日志到本地                                        │
│    └─ 输出: 本地训练日志文件                                              │
│                              ↓                                       │
│  Phase 4: 训练日志性能分析                                               │
│    └─ 解析 DEBUG 日志，提取关键指标                                       │
│    └─ 按定界决策树逐层分析                                                │
│    └─ 调用 Skill 07 生成 Step 数据对比 Excel                             │
│    └─ 生成各阶段分析报告和最终诊断报告                                     │
│    └─ 输出: 性能分析报告（关键结论 + 分析过程 + 性能瓶颈定位 + Excel 路径）  │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## ⚠️ 质量保障（强制执行）

### 禁止提前输出部分报告

**绝对禁止以下行为：**
- ❌ 在所有 Phase 未全部完成时生成"部分诊断报告"
- ❌ 在 Phase 4 分析未完成时输出"初步结论"
- ❌ 使用"诊断进行中"等模糊表述来掩盖未完成状态
- ❌ 为了快速输出而跳过必要的 Phase

**正确做法：**
- ✅ 严格按照 Phase 1 → 2 → 3 → 4 顺序完成所有阶段
- ✅ Phase 4 分析完成后，统一生成完整的性能诊断报告
- ✅ 如果某个 Phase 被跳过（如 Phase 5 可选），必须明确说明原因并记录
- ✅ 报告必须基于完整的日志数据和分析，不允许"部分数据 + 推测"

### Phase 完成检查点

在每个 Phase 完成后，必须确认以下条件全部满足才能进入下一个 Phase：

```markdown
□ Phase 1: 通用 DEBUG 日志代码已提取
  - 日志代码模板已准备（train_loop_debug.py, train_step_debug.py 等）
  - 日志分级体系已确定（L1/L2/L3）

□ Phase 2: 日志已适配并注入到用户工程
  - 代码结构已分析（框架、自定义 Loop、覆盖关系）
  - L1/L2/L3 日志已注入到对应文件
  - 语法检查通过，小步测试无报错

□ Phase 3: 远程训练已执行完成
  - SSH 连接正常，代码已同步
  - 训练已达到目标步数（默认 200 步）
  - 训练日志已取回本地
  - 日志文件完整（包含 [STEP] 等关键标签）

□ Phase 4: 性能分析已完成
  - DEBUG 日志已解析，关键指标已提取
  - 已按定界决策树逐层分析
  - 已生成性能分析报告（含关键结论 + 分析过程 + 优化建议）
  - （可选）已调用 Skill 07 生成 Excel 对比报表
```

**只有所有检查项都满足，才能生成最终诊断报告。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| Phase | 任务 | 状态 | 完成度 | 关键产出 | 备注 |
|-------|------|------|--------|---------|------|
| Phase 1 | 提取通用日志代码 | ❌/⏳/✅ | 0-100% | 日志模板集合 | — |
| Phase 2 | 适配并注入日志 | ❌/⏳/✅ | 0-100% | 修改后的代码 | — |
| Phase 3 | 远程训练执行 | ❌/⏳/✅ | 0-100% | 训练日志文件 | — |
| Phase 4 | 性能分析 | ❌/⏳/✅ | 0-100% | 诊断报告 | — |
| Phase 5 | 代码优化迭代（可选） | ❌/⏳/✅/跳过 | 0-100% | 优化对比报告 | 可选 |
```

**规则：**
1. 每完成一个 Phase 后，必须更新状态表
2. 在生成最终报告前，必须检查状态表，确认所有必选 Phase 都已完成
3. 如果有 Phase 未完成，必须继续执行，不能生成最终报告

### 报告生成前置条件

**在生成最终诊断报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Phase 1 已完成 | □ | 日志代码模板已准备 |
| Phase 2 已完成 | □ | 日志已注入到用户工程 |
| Phase 3 已完成 | □ | 训练日志已取回本地 |
| Phase 4 已完成 | □ | 性能分析已完成 |
| 关键指标已提取 | □ | [STEP] 耗时分解、[TRAIN_STEP_PROFILE] 等 |
| 瓶颈已定位 | □ | 已确定主要性能瓶颈（数据/计算/通信） |
| 优化建议已给出 | □ | 基于分析结果给出具体优化建议 |

**如果任何一项未满足：**
- ❌ **禁止生成最终诊断报告**
- ❌ **禁止输出"部分报告"或"初步结论"**
- ✅ **必须回到未完成的 Phase 继续执行**

**违反此规则的后果：**
- 诊断结论不可靠
- 可能遗漏关键性能瓶颈
- 用户可能基于错误结论做出决策

---

## 一、Phase 1：提取通用 DEBUG 日志代码

### 1.1 设计原则

1. **通用性**: 日志代码不依赖特定业务逻辑，通过 monkey-patch / hook 机制注入，不侵入用户业务代码
2. **低侵入**: 非采样步零开销（不注册 hook、不插入 sync）
3. **少同步**: 尽量仅在 rank 0 + 采样步插入 `synchronize`，避免破坏 NPU/GPU 异步流水线
4. **分层覆盖**: 覆盖 5 个关键层级——训练循环、DataLoader、Worker、Pipeline、优化器
5. **自适应**: 自动检测 NPU/CUDA 环境，选择对应的同步原语

### 1.2 日志分级体系（L1 框架层 / L2 业务层 / L3 Head 层）

> **默认级别**: L2（全覆盖）。用户可在部署时选择 L1、L2 或 L3。
> **v3.0 改进**: 所有层级均通过 hook 或 monkey-patch 注入，零代码侵入。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        日志分级架构                                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  L1 框架层日志（PyTorch / mmengine 框架代码，monkey-patch 注入）              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ ① 训练循环层  [STEP] [CROSS-RANK SPIKE] [SBN SLOW]               │   │
│  │ ② 队列监控层  [QUEUE *] [PREFETCH HEALTH] [QUEUE_DEPTH]           │   │
│  │ ③ DataLoader  [DL GET_DATA BLOCKED] [DL NEXT_DATA]                │   │
│  │ ④ TrainStep   [TRAIN_STEP_PROFILE] [MOD_DIAG]                     │   │
│  │ ⑤ Worker层    [WORKER DIAG] [WORKER SUMMARY]                      │   │
│  │ ⑥ Fetcher层   [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE]   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              ↓                                              │
│  L2 业务层日志（monkey-patch Dataset/Compose，零侵入）                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ ⑦ Dataset     [WORKER SLOW] [WORKER TASK DETAIL] [DATA INFO]      │   │
│  │ ⑧ Compose     [IO DETAIL] [LD_TRANSFORMS] [P0 STEP]               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                              ↑                                              │
│  L3 Head 层日志（模型 head 计时，register_forward_hook，完全非侵入）      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ ⑨ Head计时      [HEAD TIMING] [HEAD HOOK]                        │   │
│  │   - 各 head forward 耗时 (perception_head, pnp_model, ...)         │   │
│  │   - 各 head 子模块耗时 (mapformer, centerline_topo, ...)           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**分级说明**:

| 级别 | 定义 | 注入方式 | 需改动文件 | 能定界范围 |
|------|------|----------|-----------|-----------|
| **L1 框架层** | 仅 monkey-patch PyTorch / mmengine 内部代码 | monkey-patch 类/方法 | 无需改动（import inject_debug_hooks 即可） | 训练循环 → DataLoader → Worker → TrainStep → forward/backward |
| **L2 业务层**（默认） | L1 + monkey-patch 用户 Dataset / Compose | L1 + monkey-patch Dataset.getitem + Compose.__call__ | 无需改动 | L1 + Pipeline 每个 transform → 具体业务函数 |
| **L3 Head 层** | L1+L2 + 模型 head 计时 | L1+L2 + register_forward_hook | 无需改动 | L1+L2 + 各 head forward 耗时分解 |

**部署配置**:
```python
# 方式 1: 通过环境变量配置（推荐）
DEBUG_LOG_LEVEL=L2 python train.py  # L1/L2/L3

# 方式 2: 通过代码配置
import inject_debug_hooks
inject_debug_hooks.inject_all(level="L2")
```

### 1.3 日志注入点总览（按分级分组）

#### L1 框架层 — PyTorch / mmengine 框架代码（monkey-patch 注入，零侵入）

| 层级 | 注入点 | 日志标签 | 注入方式 | 代码模板 | 覆盖风险 |
|------|--------|----------|----------|----------|----------|
| 训练循环 | `Loop.run_epoch()` / `run_iter()` | `[STEP]` `[CROSS-RANK SPIKE]` | monkey-patch Loop 类方法 | `templates/train_loop_debug.py` | 低（自动探测 Loop 类） |
| 训练循环 | `SyncBatchNorm.forward` | `[SBN SLOW]` | register_forward_hook | 同上 | 低 |
| 队列监控 | `Queue.put/get` | `[QUEUE PUT SLOW]` `[QUEUE GET SLOW]` | monkey-patch `multiprocessing.Queue` | 同上 | 低 |
| 队列监控 | `Loop.run_epoch()` 内部 | `[PREFETCH HEALTH]` `[QUEUE_DEPTH]` | monkey-patch Loop.run_epoch | 同上 | 低 |
| DataLoader | `_MultiProcessingDataLoaderIter` | `[DL GET_DATA BLOCKED]` `[DL NEXT_DATA]` | monkey-patch 内部方法 | 同上 | 低 |
| TrainStep | `MMDistributedDataParallel.train_step` | `[TRAIN_STEP_PROFILE]` `[MOD_DIAG]` | monkey-patch `train_step` | `templates/train_step_debug.py` | 低 |
| **Forward 子模块** | 模型子模块 `forward()` | **`[FORWARD_HOOK]`** | register_forward_hook | 同上 | 低 |
| **Backward 拆分** | `optim_wrapper.backward()` | **`[BACKWARD_SPLIT]`** | register_post_accumulate_grad_hook | 同上 | 低 |
| **梯度范数** | 全参数 grad | **`[GRAD_NORM]`** | backward 后计算 grad norm | 同上 | 低 |
| **Backward 跨 rank** | `dist.all_gather` | **`[BACKWARD_BARRIER]`** | backward 后 all_gather | 同上 | 低 |
| Worker | `_worker_loop` | `[WORKER DIAG]` `[WORKER SUMMARY]` | monkey-patch `_worker_loop` 函数 | `templates/fetch_worker_debug.py` | 低（⚠️ NPU 需检测覆盖） |
| Fetcher | `_MapDatasetFetcher.fetch` | `[FETCH BATCH]` `[FETCH SAMPLE SLOW]` | monkey-patch `fetch` 方法 | 同上 | 低（⚠️ NPU 需检测覆盖） |

> **覆盖风险说明（v3.0 改进）**: v3.0 通过 monkey-patch 方式注入，大部分不再受 cp 覆盖影响。
> ⚠️ Worker/Fetcher 的 monkey-patch 需要确保在 cp 覆盖之后、DataLoader 创建之前执行。
> 调用 `fetch_worker_debug.check_npu_override()` 检测覆盖关系。

> **自定义训练循环说明**: 当业务工程自定义了训练循环（如 `CustomTrainLoop(BaseLoop)`），
> 训练循环层日志通过 monkey-patch 自定义 Loop 类的 run_epoch/run_iter 方法注入，
> 无需直接修改自定义文件。

#### L2 业务层 — 用户业务代码（monkey-patch 注入，零侵入）

| 层级 | 注入点 | 日志标签 | 注入方式 | 代码模板 |
|------|--------|----------|----------|----------|
| Dataset | `Dataset.__getitem__()` / `getitem()` | `[WORKER SLOW]` `[WORKER TASK DETAIL]` `[WORKER DATA INFO]` | monkey-patch Dataset 方法（自动探测子类） | `templates/dataset_debug.py` |
| Compose | `Compose.__call__()` | `[IO DETAIL]` `[LD_TRANSFORMS]` | monkey-patch Compose.__call__ | 同上 |

#### L3 Head 层 — 模型 head 计时（register_forward_hook，完全非侵入）

| 层级 | 注入点 | 日志标签 | 注入方式 | 代码模板 |
|------|--------|----------|----------|----------|
| Head 计时 | 各 head 模块 `forward()` | `[HEAD HOOK]` `[HEAD TIMING]` | register_forward_hook + register_forward_pre_hook | `templates/head_timing_debug.py` |

**L3 Head 层详细说明**:

```
模型 forward 调用链:
  train_step
  ├─ data_preprocessor
  ├─ self(**data)  ← forward
  │  ├─ backbone (shared)
  │  ├─ perception_head
  │  │  ├─ mapformer_head
  │  │  ├─ centerline_topo_head
  │  │  ├─ ego_trajectory_head
  │  │  └─ drive_boundary_head
  │  └─ pnp_model
  │     ├─ pnp_pre_selector_head
  │     ├─ pnp_ego_trajectory_head
  │     └─ pnp_ego_trajectory_rl_head
  ├─ parse_losses
  └─ update_params (backward)

L3 能定界:
  ✅ 各 head forward 耗时 → [HEAD HOOK] perception_head=1.2s pnp_model=0.5s
  ✅ 各 head 子模块耗时 → [HEAD HOOK] mapformer=0.4s centerline=0.3s ...
  ✅ 定位训练计算慢 → 哪个 head 最慢
```

**Head 计时方案（v3.0: 统一使用 register_forward_hook）**:

| 方案 | 侵入性 | 粒度 | 适用场景 | 复杂度 |
|------|--------|------|----------|--------|
| **register_forward_hook**（v3.0 唯一方案） | 最低（完全非侵入） | Module 级 | forward 耗时（不含 loss） | 低 |

**使用方式**:
```python
# 方式 1: 通过 inject_debug_hooks 统一注入（推荐）
import inject_debug_hooks
inject_debug_hooks.inject_all(level="L3", model=model)

# 方式 2: 延迟注入（模型构建后）
from inject_debug_hooks import inject_head_hooks
timings, hooks = inject_head_hooks(model)

# 方式 3: 指定 head 配置
from head_timing_debug import patch_head_timing
head_configs = {
    'perception_head': 'perception_head',
    'pnp_model': 'pnp_model',
}
timings, hooks = patch_head_timing(model, head_configs)
```

### 1.4 各级日志诊断能力对比

```
L1 能定界（完整诊断链路）:

  ┌─ 训练循环层 ─────────────────────────────────────────────────────────────┐
  │ ✅ 总耗时分解     → [STEP] total / data_load / train / gpu_idle         │
  │ ✅ 跨 rank 不均衡 → [CROSS-RANK SPIKE] max/min/ratio                    │
  │ ✅ SyncBatchNorm  → [SBN SLOW] allgather 耗时                           │
  └──────────────────────────────────────────────────────────────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼ data_load 高                          ▼ train 高
  ┌─ 数据侧诊断链路 ─────────────┐    ┌─ 计算侧诊断链路 ──────────────────┐
  │ ✅ DataLoader 阻塞             │    │ ✅ TrainStep 分解                 │
  │   [DL GET_DATA BLOCKED]       │    │   [TRAIN_STEP_PROFILE]            │
  │ ✅ 队列饥饿/背压               │    │   preproc/forward/parse_loss/     │
  │   [PREFETCH HEALTH]           │    │   backward/opt_step/zero_grad     │
  │   [QUEUE_DEPTH]               │    │ ✅ Forward 子模块分解              │
  │ ✅ Worker 整体诊断             │    │   [FORWARD_HOOK]                  │
  │   [WORKER DIAG] fetch/idle    │    │   各子模块 forward 耗时            │
  │ ✅ Fetcher batch 均匀性        │    │ ✅ Backward 拆分                   │
  │   [FETCH BATCH] max/min/spread│    │   [BACKWARD_SPLIT]                │
  │ ✅ Worker 空闲分析             │    │   autograd vs allreduce_tail      │
  │   idle 高 → DDP barrier 反压  │    │ ✅ Backward 跨 rank 均衡           │
  │ ✅ 磁盘 IO                    │    │   [BACKWARD_BARRIER] straggler    │
  │   [WORKER DIAG] pio 高        │    │ ✅ 梯度范数异常                    │
  │ ❌ Worker 内哪个 pipeline 慢   │    │   [GRAD_NORM] clip 触发检测        │
  │   → 需 L2 [WORKER TASK DETAIL]│    │ ❌ Forward 内具体 loss head 分解   │
  │ ❌ 哪个 transform 慢           │    │   → 需 L2 [FORWARD_TASK]          │
  │   → 需 L2 [IO DETAIL]         │    │ ❌ Pipeline 级耗时分解             │
  └───────────────────────────────┘    │   → 需 L2 [LD_TRANSFORMS]         │
                                       └───────────────────────────────────┘

L2 在 L1 基础上额外定界（业务代码层）:
  ✅ Pipeline 级分解 → [WORKER TASK DETAIL] 各 pipeline 耗时
  ✅ Transform 级分解 → [IO DETAIL] 每个 transform 耗时
  ✅ Pipeline 汇总 → [LD_TRANSFORMS] 各 pipeline 总耗时
  ✅ 数据复杂度 → [WORKER DATA INFO] 样本特征描述

L3 在 L1+L2 基础上额外定界（Head 计时层）:
  ✅ 各 head forward 耗时 → [HEAD TIMING] perception_head=1.2s pnp_model=0.5s
  ✅ 各 head 子模块耗时 → [HEAD HOOK] mapformer=0.4s centerline=0.3s ...
  ✅ 定位训练计算慢 → 哪个 head 最慢
```

### 1.5 日志代码提取规则

提取代码时遵循以下规范：

```python
# ===== 通用同步函数（自动适配 NPU/CUDA/CPU） =====
_sync = (torch.npu.synchronize
         if hasattr(torch, 'npu') and torch.npu.is_available()
         else (torch.cuda.synchronize
               if torch.cuda.is_available()
               else (lambda: None)))

# ===== 通用 rank 获取 =====
_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

# ===== 通用计时 =====
import time as _tmod
_t0 = _tmod.time()
# ... 被测量代码 ...
_dt = _tmod.time() - _t0

# ===== 采样控制（减少日志量和 sync 开销） =====
_do_log = (_step_cnt % SAMPLE_INTERVAL == 0 or _total_time > SLOW_THRESHOLD)

# ===== 只在 rank 0 打印 =====
if _rank == 0 and _do_log:
    print(f"[TAG] field1={val1} field2={val2}")
```

### 1.6 通用日志代码模板

> **完整的代码模板文件参见 L3 资源层**: `templates/` 目录下各文件

核心模板列表：

| 模板文件 | 内容 | 日志级别 | 注入目标 | 注入方式 |
|----------|------|----------|----------|----------|
| **`templates/inject_debug_hooks.py`** | **统一注入入口** | 全部 | 所有层级 | 调用各 patch 函数 |
| `templates/train_loop_debug.py` | 训练循环 monkey-patch：`[STEP]` `[CROSS-RANK SPIKE]` `[SBN SLOW]` 队列监控 | L1 | Loop.run_epoch/run_iter | monkey-patch |
| `templates/train_step_debug.py` | train_step monkey-patch：`[TRAIN_STEP_PROFILE]` `[MOD_DIAG]` forward/backward 分解 | L1 | MMDistributedDataParallel | monkey-patch |
| `templates/fetch_worker_debug.py` | Fetcher + Worker 计时：`[FETCH *]` `[WORKER DIAG]` | L1 | _MapDatasetFetcher + _worker_loop | monkey-patch |
| `templates/dataset_debug.py` | Dataset getitem 计时 + Compose 计时：`[WORKER SLOW]` `[IO DETAIL]` | L2 | Dataset.getitem + Compose.__call__ | monkey-patch |
| `templates/head_timing_debug.py` | Head 计时：`[HEAD HOOK]` `[HEAD TIMING]` | L3 | 模型各 head 模块 | register_forward_hook |
| `templates/analysis_report_template.py` | 分析报告模板（含 Excel 路径和 Step 数据对比字段） | — | 输出阶段 | — |

**关联 Skill**:
| Skill | 路径 | 关系 |
|-------|------|------|
| **Skill 07** | `skill/07-step-data-comparison-tool/` | Phase 4 调用，生成 Step 数据对比 Excel（time/data_time/memory 趋势 + 汇总统计） |

---

## 二、Phase 2：适配新工程 & 注入 DEBUG 日志

### 2.1 信息收集清单

注入前需收集用户工程信息（参见「输入模板」）：

| 信息项 | 必需 | 说明 |
|--------|------|------|
| 训练框架 | ✅ | mmengine / 自定义 / 其他 |
| 训练机型 | ✅ | 560T / 752T / 910B / A100 / H100 |
| 代码仓库路径 | ✅ | 远程服务器上的代码根目录 |
| 启动脚本路径 | ✅ | 如 `tools/dist_train.sh` |
| 配置文件路径 | ✅ | 如 `configs/xxx.py` |
| 框架文件覆盖目录 | ⚠️ | 如 `npu_plugin/bind_core_opt/`（NPU 环境常覆盖 worker.py/fetch.py/syncbatchnorm.py 等） |
| 自定义训练循环文件 | ⚠️ | 如 `train_loop.py`（自定义 Loop 时需指定，标准 mmengine 可自动定位） |
| 核心训练循环文件 | ⚠️ | 如 `train_loop.py`，框架为 mmengine 时可自动定位 |
| 核心模型定义文件 | ⚠️ | 如 `perception_onemodel.py` |
| Dataset 类定义文件 | ⚠️ | 如 `main_dataset.py` |
| Worker 修改文件 | ⚠️ | 如 NPU 环境下的 `worker.py` `fetch.py`（需确认是否在覆盖目录中） |
| 日志输出路径 | ✅ | 训练日志输出的目录 |

### 2.2 代码结构自动探测

```
步骤 2.2.1: 探测训练框架
  - 检查 import 语句：import mmengine → mmengine 框架
  - 检查 registry：@LOOPS.register_module() → 自定义 Loop
  - 检查 model wrapper：MMDistributedDataParallel → mmengine DDP

步骤 2.2.2: 定位关键文件
  - grep "class.*TrainLoop" → 训练循环文件
  - grep "train_step" → model wrapper 文件
  - grep "class.*Dataset.*:" → Dataset 定义文件
  - grep "_worker_loop\|_MapDatasetFetcher" → Worker/Fetcher 文件
  - grep "def forward_train\|def train_step" → 模型定义文件

步骤 2.2.3: 分析代码结构
  - 训练循环是否继承 mmengine TrainLoop？
    - 是 → 使用 run_epoch/run_iter monkey-patch
    - 否 → 需要分析自定义训练循环结构
  - 训练循环是否有自定义实现（继承 BaseLoop 或其他）？
    - 是 → 检测自定义 Loop 类，在其 run_iter / run_epoch 中直接加日志
    - 否 → 走标准 mmengine TrainLoop monkey-patch
  - 模型是否使用 DDP wrapper？
    - 是 → monkey-patch train_step
    - 否 → 直接在模型 train_step 中注入
  - Dataset 是否使用 Compose pipeline？
    - 是 → 替换 Compose 类添加计时
    - 否 → 需要在 getitem 内手动添加
  - Worker 是否被 NPU plugin 替换？
    - 是 → 修改 NPU plugin 中的 worker.py/fetch.py
    - 否 → 使用 PyTorch 原生 _worker_loop

步骤 2.2.4: 检测框架文件覆盖（⚠️ L1 关键步骤）
  很多工程（尤其 NPU 环境）会在业务代码中重写框架文件，启动时 cp 覆盖。
  必须检测这种覆盖，否则日志加在框架原始文件中会被覆盖丢失。

  检测方法:
    ① 搜索启动脚本中的 cp 覆盖命令:
       grep -E "cp.*\\.py\s+\\\$TORCH_PATH|cp.*\\.py\s+\\\$TORCH_NPU_PATH" tools/*.sh
       典型输出:
         cp worker.py    $TORCH_PATH/utils/data/_utils/
         cp fetch.py     $TORCH_PATH/utils/data/_utils/
         cp pin_memory.py $TORCH_PATH/utils/data/_utils/
         cp syncbatchnorm.py $TORCH_NPU_PATH/utils/
         cp batchnorm.py $TORCH_PATH/nn/modules/

    ② 搜索工程中的框架覆盖目录:
       find . -name "worker.py" -path "*/bind_core*" -o -name "fetch.py" -path "*/npu_plugin*"
       常见目录: npu_plugin/bind_core_opt/, custom_npu_plugin/

    ③ 记录覆盖映射关系:
       框架文件                          ← 业务覆盖文件
       torch/utils/data/_utils/worker.py ← npu_plugin/bind_core_opt/worker.py
       torch/utils/data/_utils/fetch.py  ← npu_plugin/bind_core_opt/fetch.py
       torch/utils/data/_utils/pin_memory.py ← npu_plugin/bind_core_opt/pin_memory.py
       torch/nn/modules/batchnorm.py     ← npu_plugin/bind_core_opt/batchnorm.py
       torch_npu/utils/syncbatchnorm.py  ← npu_plugin/bind_core_opt/syncbatchnorm.py
       torch/distributed/elastic/agent/server/local_elastic_agent.py
                                         ← npu_plugin/bind_core_opt/local_elastic_agent.py

  覆盖检测结果用途:
    → v3.0: 通过 monkey-patch 方式注入，不再受 cp 覆盖影响
    → 但仍需确保 inject_all() 在 cp 覆盖之后执行
    → 调用 fetch_worker_debug.check_npu_override() 检测覆盖关系
    → 例: Worker/Fetcher 日志 → monkey-patch 在 cp 之后自动生效
    → 例: SBN 日志 → register_forward_hook 不受 cp 影响

步骤 2.2.5: 检测自定义训练循环（⚠️ L1 关键步骤）
  很多业务工程不直接使用 mmengine TrainLoop，而是自定义实现训练循环。
  这种情况下，训练循环层日志（[STEP]、队列监控等）必须直接注入到自定义文件中。

  检测方法:
    ① 搜索继承 BaseLoop 或 TrainLoop 的自定义类:
       grep -rn "class.*Loop.*BaseLoop\|class.*Loop.*TrainLoop" --include="*.py" .
       典型输出:
         engine/loops/train_loop.py: class CustomTrainLoop(BaseLoop):

    ② 搜索包含 train_step 调用和队列监控的训练循环文件:
       grep -rn "runner.model.train_step\|self.runner.model.train_step" --include="*.py" .

    ③ 确认自定义 Loop 的关键方法:
       - run() 或 run_epoch() — epoch 级循环，适合注入队列监控
       - run_iter() — 单步迭代，适合注入 [STEP]、[CROSS-RANK SPIKE]

    ④ 分析自定义 Loop 内部结构，确定注入点:
       - 找到 model.train_step() 调用位置 → 前后插入计时（[STEP]）
       - 找到 dataloader 迭代位置 → 插入 data_load 计时
       - 找到 epoch 循环内部 → 插入 [PREFETCH HEALTH]、[QUEUE_DEPTH]
       - 找到 SyncBatchNorm 使用 → 插入 _register_sbn_hooks()

  自定义 Loop 日志注入方式（v3.0 — monkey-patch，零侵入）:
    → monkey-patch 自定义 Loop 类的 run_epoch/run_iter 方法
    → 通过 _detect_loop_class() 自动探测自定义 Loop
    → 也可手动指定: patch_train_loop(CustomTrainLoop)
    → 属于 L1 框架层日志（因为 TrainLoop 本身是框架级组件）
    → 模板参考: templates/train_loop_debug.py

  自动探测逻辑:
    1. 遍历 BaseLoop.__subclasses__()
    2. 检查是否有 run_iter + run_epoch 方法
    3. 找到第一个匹配的类作为 patch 目标

  实际案例（当前工程）:
    类:   CustomTrainLoop(BaseLoop) — 自定义训练循环
    注入的日志（通过 monkey-patch，无需修改文件）:
      - run_iter()  → [STEP] [CROSS-RANK SPIKE]
      - run_epoch() → [PREFETCH HEALTH] [QUEUE_DEPTH] [QUEUE STATE] [QUEUE TREND]
      - Queue       → [QUEUE PUT SLOW] [QUEUE GET SLOW]
      - SBN         → [SBN SLOW]
```

### 2.3 注入执行流程

> **v3.0 核心改进**: 所有日志注入通过 `inject_debug_hooks.py` 统一入口完成，
> **无需修改任何用户代码**。仅需在训练启动时 import 注入脚本。

```
═══════════════════════════════════════════════════════════
 v3.0 统一注入流程（零侵入）
═══════════════════════════════════════════════════════════

1. 将模板文件复制到工程目录（或添加到 Python path）
   cp templates/inject_debug_hooks.py <project_dir>/
   cp templates/train_loop_debug.py <project_dir>/
   cp templates/train_step_debug.py <project_dir>/
   cp templates/fetch_worker_debug.py <project_dir>/
   cp templates/dataset_debug.py <project_dir>/
   cp templates/head_timing_debug.py <project_dir>/

2. 在训练启动脚本中添加一行 import（唯一需要修改的文件）

   【方式 A: 直接 import（推荐）】
   在 tools/train.py 或启动脚本最前面添加:
     import inject_debug_hooks
     inject_debug_hooks.inject_all()

   【方式 B: 通过环境变量控制级别】
   DEBUG_LOG_LEVEL=L2 python tools/train.py configs/xxx.py 8

   【方式 C: 在 config 文件中 import】
   # configs/xxx.py 开头添加
   import inject_debug_hooks; inject_debug_hooks.inject_all()

   【方式 D: 命令行注入（完全不修改任何文件）】
   python -c "import inject_debug_hooks; inject_debug_hooks.inject_all()" \
       tools/train.py configs/xxx.py 8

3. inject_all() 内部自动执行:

   L1 框架层（自动，零侵入）:
     ├─ _patch_queue_monitor()        ← monkey-patch Queue.put/get
     ├─ _patch_dataloader_iter()      ← monkey-patch DataLoaderIter._next_data
     ├─ _patch_fetcher()              ← monkey-patch _MapDatasetFetcher.fetch
     ├─ _patch_worker_loop()          ← monkey-patch _worker_loop
     ├─ _patch_train_loop()           ← monkey-patch Loop.run_epoch/run_iter
     ├─ _patch_train_step()           ← monkey-patch MMDistributedDataParallel.train_step
     └─ _register_sbn_hooks(model)    ← register_forward_hook on SyncBatchNorm

   L2 业务层（自动，零侵入）:
     ├─ _patch_compose()              ← monkey-patch Compose.__call__
     └─ _patch_dataset()              ← monkey-patch Dataset.getitem（自动探测子类）

   L3 Head 层（需 model 参数，零侵入）:
     └─ _register_head_hooks(model)   ← register_forward_hook on head modules

═══════════════════════════════════════════════════════════
 注入时序要求
═══════════════════════════════════════════════════════════

  训练启动
  ├─ import inject_debug_hooks       ← 加载所有 patch 函数
  ├─ inject_all(level="L2")          ← 执行 L1+L2 monkey-patch
  │   ├─ 必须在 DataLoader 创建之前（worker fork 之前）
  │   └─ 必须在模型构建之后（L3 需要 model）
  ├─ DataLoader 创建                 ← worker 进程继承 patch 后的代码
  ├─ 模型构建
  ├─ inject_head_hooks(model) [L3]   ← 注册 head forward hooks
  └─ 训练开始 ...

═══════════════════════════════════════════════════════════
 NPU 环境注意事项
═══════════════════════════════════════════════════════════

  如果项目有 NPU plugin 覆盖框架文件（如 cp worker.py $TORCH_PATH/...）:
    1. 确保 inject_all() 在 cp 命令之后执行
    2. 调用 fetch_worker_debug.check_npu_override() 检测覆盖关系
    3. 如果有覆盖，在覆盖后的模块上执行 patch

═══════════════════════════════════════════════════════════
 回滚方式
═══════════════════════════════════════════════════════════

  方式 1: 移除 import（推荐）
    删除训练启动脚本中的 import inject_debug_hooks 即可

  方式 2: 显式回滚
    from inject_debug_hooks import rollback
    rollback()
```

═══════════════════════════════════════════════════════════
 通用收尾
═══════════════════════════════════════════════════════════

7. 验证修改
   - 语法检查：python -c "import xxx"
   - 小步测试：跑 5 步确认无报错
```

### 2.4 注入原则

1. **hook 优先**: 优先使用 `register_forward_hook`（PyTorch 原生机制，最安全）
2. **monkey-patch 次之**: 其次使用 monkey-patch（保存原始引用，可回滚）
3. **零侵入**: 不修改任何用户业务代码或框架源文件
4. **统一入口**: 通过 `inject_debug_hooks.py` 统一注入，按 `DEBUG_LOG_LEVEL` 分级控制
5. **幂等注入**: 每个 patch 只执行一次，重复调用安全
6. **import 内嵌**: 所有 `import time/dist/os` 放在函数内部，避免污染模块级 import
7. **rank 0 打印**: 除非特别需要（如 Worker 侧日志），只在 rank 0 打印
8. **采样步控制**: 非采样步不插入 sync，保持原有 sync 次数不变
9. **异常安全**: 所有诊断代码用 try-except 包裹，不影响训练正常进行
10. **环境自适应**: 自动检测 NPU/CUDA，选择对应同步函数
11. **可回滚**: 所有 patch 均保存原始引用，通过 `rollback()` 可恢复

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
| Python/conda 环境 | ⚠️ | 如需激活特定 conda 环境 |

### 3.2 训练执行流程

```bash
# 步骤 1: SSH 连接
ssh user@host -p port

# 步骤 2: 激活环境（如需要）
source activate xxx  # 或 conda activate xxx

# 步骤 3: 进入代码目录
cd /path/to/project

# 步骤 4: 启动训练（后台运行，日志输出到指定路径）
nohup bash tools/dist_train.sh configs/xxx.py 8 \
    --work-dir /path/to/workdir > /path/to/workdir/train.log 2>&1 &

# 步骤 5: 监控训练进度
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

### 3.4 日志取回清单

训练终止后，需取回以下文件：

```
必选:
  - train.log                    # 主训练日志（含所有 DEBUG 标签）
  - 日志目录下所有 worker-*.log    # Worker 进程日志（如有多日志文件输出）

可选:
  - configs/xxx.py               # 配置文件（用于后续分析）
  - tools/dist_train.sh          # 启动脚本（用于复现）
  - 前 5 步的完整日志              # 用于验证 [MOD_DIAG] 输出
```

---

## 四、Phase 4：训练日志性能分析

### 4.1 预热阶段过滤（Warmup Skip）

> **重要规则**: 分析时必须 **跳过前 10 步**（`step < 10`），过滤掉 NPU kernel 编译 / ACLNN cache warmup 等不稳定数据。

**原因**:
- 前 10 步 forward 耗时可达 100s+（NPU kernel 编译），不代表稳态性能
- DataLoader worker 预热（首 batch 等待所有 worker 启动）导致 data_load 异常
- Queue 状态在初始填充阶段不代表稳态

**实施方式**:
```
# 所有带 step 字段的日志标签，均过滤 step < 10:
- [STEP]: 过滤 step < 10
- [TRAIN_STEP_PROFILE]: 过滤 step < 10
- [CROSS-RANK SPIKE]: 过滤 step < 10
- [DL GET_DATA BLOCKED]: 过滤 rcvd < 10（rcvd 等价于已消费步数）
- [QUEUE STATE] / [QUEUE TREND] / [PREFETCH HEALTH]: 过滤 step < 10
- [QUEUE_DEPTH]: 过滤 step < 10

# 无 step 字段的 Worker 侧标签（WORKER SLOW 等）不过滤，
# 但需注意首批数据可能受 warmup 影响
```

**参数**: `warmup_skip_steps = 10`（默认值，可通过输入模板覆盖）

### 4.2 日志解析流程

```
步骤 4.2.1: 提取关键日志行（过滤 step >= warmup_skip_steps）
  grep -E "\[STEP\]|\[TRAIN_STEP_PROFILE\]|\[CROSS-RANK SPIKE\]|\
           \[DL GET_DATA BLOCKED\]|\[DL NEXT_DATA\]|\
           \[QUEUE STATE\]|\[QUEUE TREND\]|\[PREFETCH HEALTH\]|\
           \[QUEUE_DEPTH\]|\[QUEUE PUT SLOW\]|\[QUEUE GET SLOW\]|\
           \[WORKER SLOW\]|\[WORKER TASK DETAIL\]|\[WORKER DATA INFO\]|\
           \[WORKER DIAG\]|\[WORKER SUMMARY\]|\
           \[FETCH BATCH\]|\[FETCH SAMPLE SLOW\]|\[FETCH COLLATE SLOW\]|\
           \[LD_TRANSFORMS\]|\[PARSE_LABEL\]|\[PARSE_INFO\]|\
           \[IO DETAIL\]|\[SBN SLOW\]|\
           \[EPOCH QUEUE SUMMARY\]|\[MOD_DIAG\]|\
           \[FORWARD_TASK\]|\[FORWARD_CROSS_ATTN\]|\[FORWARD_HOOK\]|\
           \[BACKWARD_SPLIT\]|\[BACKWARD_BARRIER\]|\[GRAD_NORM\]|\
           \[SOAP_PROFILE\]|\[MARKING_LOSS_TIMER\]|\
           \[CENTERLINE_PROF\]|\[FIX_INTERSECTION_PROF\]" \
           train.log > debug_logs_extracted.txt

步骤 4.2.2: 统计基础指标
  - 总步数、平均 step 耗时
  - data_load 平均值 / P95 / max
  - train 平均值 / P95 / max
  - 慢步数（total > 阈值）及占比
  - 队列饥饿次数（starve_steps）

步骤 4.2.3: 提取各标签的关键字段值
  - [STEP]: data_load, train, total, sync_after, gpu_idle
  - [TRAIN_STEP_PROFILE]: preproc, forward, parse_loss, backward, opt_step, zero_grad
  - [FORWARD_HOOK]: 各子模块 forward 耗时 top-5
  - [BACKWARD_SPLIT]: autograd, allreduce_tail
  - [GRAD_NORM]: grad_norm, threshold, clipped
  - [BACKWARD_BARRIER]: max, min, gap, straggler_rank
  - [DL GET_DATA BLOCKED]: wait, qsize
  - [WORKER SLOW]: pio, task, getinfo, pack
  - [WORKER DIAG]: fetch, idx_wait, idle, put
  - [WORKER TASK DETAIL]: breakdown 各子 pipeline
  - [FETCH BATCH]: total_getitem, max_sample, min_sample, spread
  ...

步骤 4.2.4: 调用 Skill 07「step数据对比工具」生成 Excel 报表（⚠️ 关键步骤）
  当用户提供 2 个日志文件进行对比时（如 1node vs 2node，或优化前 vs 优化后），
  必须调用 Skill 07 生成 Excel 报表，用于：
    - 平均单步耗时对比（time/data_time/memory）
    - 比值分析（优化前后线性度评估）
    - 趋势可视化（5 张对比曲线图）

  调用方式:
    python ${SKILL_07_DIR}/scripts/parse_training_log.py <log1> <log2> \
      -o <output_dir>/step_compare_{timestamp}.xlsx \
      -skip 10 -max <end_step - start_step>

  输出:
    - Excel 文件路径（附在分析报告 §一、关键结论 末尾）
    - 汇总统计 Sheet 中的平均 time / data_time 值
      → 直接用于填充分析报告中的「平均 step 耗时」「平均 data_load」等字段

  当只有 1 个日志文件时:
    - 仍调用 Skill 07（传入同一文件 2 次）生成单日志明细 Excel
    - 或仅输出 §4.2.2/§4.2.3 的统计结果

  Skill 07 路径: ${SKILL_DIR}/../07-step-data-comparison-tool/log_analysis_skill/
```

### 4.2 性能定界决策树

> **详细决策树参见 39 号文档《训练性能瓶颈快速定界指南》**
> **队列耗尽定界案例参见 `reference/case_studies_index.md` 第四章**

#### 第一层：数据侧 vs 计算侧

```
看 [STEP] 日志:
  data_load >> 1s  →  【数据侧问题】→ 进入 4.3.1
  train >> 正常     →  【计算侧问题】→ 进入 4.3.2
  after >> 0.1s    →  【Hook/日志开销】
  total 周期性高    →  看 [CROSS-RANK SPIKE] ratio
```

#### 4.3.1 数据侧下钻路径

> **⚠️ 队列耗尽 ≠ Worker 慢**：队列耗尽可能是 Worker 生产不足（案例 A），也可能是训练计算慢导致队列饱和（案例 B），还可能是 DDP 通信阻塞（案例 C）。详见 `reference/case_studies_index.md` 第四章。

```
[STEP] data_load 高
  → [PREFETCH HEALTH] health=STARVED?
    → YES → 队列饥饿，worker 生产不足
      → [QUEUE_DEPTH] EXHAUSTED=True?
        → YES → worker 生产跟不上消费（案例 A: 队列写入不及）
          → 看 [WORKER DIAG] 区分根因:
            ├─ fetch 高, idle 低 → Worker 数据处理慢
            │   → [WORKER SLOW] 看 pio vs task:
            │     ├─ task >> pio → 计算密集
            │     │   → [WORKER TASK DETAIL] breakdown → 哪个 pipeline 慢
            │     │     → L2: [LD_TRANSFORMS] → [IO DETAIL] → 具体 transform
            │     ├─ pio > 3s → 磁盘 IO 问题
            │     └─ pio ≈ task → IO + 计算混合
            ├─ idle 高 → DDP barrier 反向阻塞（案例 C: DDP 反向阻塞）
            │   （worker 完成工作后等待主进程消费，主进程被 DDP allreduce 阻塞）
            │   → 非数据侧问题，应看计算侧 [BACKWARD_BARRIER]
            └─ put 高 → 队列满，put 被阻塞
                → 可能是训练计算慢导致队列饱和（案例 B）
                → 看 [TRAIN_STEP_PROFILE] forward/backward 是否偏高
        → NO  → 队列容量不足（prefetch_factor 过小）
    → NO → health=OK，data_load 高可能是首次等待
  → [DL GET_DATA BLOCKED] wait > 5s + qsize=0?
    → YES → 队列耗尽，确认 worker 慢或训练计算慢
      → 组合分析 [WORKER DIAG] + [TRAIN_STEP_PROFILE] 判断根因
    → NO  → 间歇性阻塞
  → [WORKER DIAG] 分解 worker 时间:
    → fetch 高 → worker 数据处理慢
      → [FETCH BATCH] 看 batch 内样本均匀性
        → spread 大 → batch 内有慢样本
      → [WORKER SLOW] 看 pio vs task:
        → task >> pio → 计算密集
          → [WORKER TASK DETAIL] breakdown → 哪个 pipeline 慢
            → L2: [LD_TRANSFORMS] → [IO DETAIL] → 具体 transform
        → pio > 3s → 磁盘 IO 问题
        → pio ≈ task → IO + 计算混合
    → idx_wait 高 → 主进程发 index 慢
    → idle 高 → DDP barrier 反向阻塞（案例 C）
      → 非数据侧问题，应看计算侧 [BACKWARD_BARRIER]
      → 特征: [CROSS-RANK SPIKE] ratio > 1.5, [BACKWARD_BARRIER] gap > 0.5s
    → put 高 → 队列满，put 被阻塞
      → 同 Queue 满载背压（案例 B: 训练计算慢导致队列饱和）
      → 特征: [TRAIN_STEP_PROFILE] forward/backward 偏高, [STEP] train >> data_load
```

#### 4.3.2 计算侧下钻路径

```
[STEP] train 高
  → [TRAIN_STEP_PROFILE] 分解:
    → preproc 高 → data_preprocessor 开销
      → 检查数据格式转换 / tensor 拷贝
    → forward 高
      → L1 下钻:
        → [FORWARD_HOOK] 各子模块 forward 耗时 top-5
          → backbone 慢 → 特征提取计算量大
          → neck 慢 → 多尺度融合开销
          → 某 head 慢 → 该 head 计算量大
        → [CROSS-RANK SPIKE] 全 rank 一致 vs 仅个别 rank?
          → 全 rank 一致 → batch 复杂度高 / kernel cache miss
          → 仅个别 rank → NPU die 问题 / 硬件异常
      → L2 下钻（需业务代码）:
        → [FORWARD_TASK] 各 head loss 分解
        → [FORWARD_CROSS_ATTN] cross-attention 耗时
      → ⚠️ 如果同时出现队列满（案例 B）:
        → [QUEUE_DEPTH] qsize=capacity, [QUEUE PUT SLOW] blocked 高
        → [WORKER DIAG] idle 高, fetch 低
        → 根因: 训练计算慢，主进程消费不及时，队列饱和
        → 优化方向: 优化 forward/backward，而非增加 worker
    → backward 高
      → L1 下钻:
        → [BACKWARD_SPLIT] autograd vs allreduce_tail
          → allreduce_tail >> 0 → DDP 通信瓶颈
            → 单卡: allreduce_tail ≈ 0（正常）
            → 多机: allreduce_tail > 1.0s → cross-host allreduce 慢
          → autograd >> 正常 → 计算图复杂度问题
        → [BACKWARD_BARRIER] 跨 rank backward 均衡性
          → gap > 0.5s → 存在 straggler rank
            → straggler_rank 固定 → 硬件/die 问题
            → straggler_rank 随机 → 数据切片不均
        → [GRAD_NORM] 梯度范数
          → clipped=YES → clip_grad 触发，backward 含额外计算
          → grad_norm 突增 → 训练不稳定 / loss spike
      → L2 下钻（需业务代码）:
        → 各 head backward 耗时分解
      → ⚠️ 如果同时出现队列满（案例 B）:
        → 根因: backward 慢导致主进程消费不及时
        → 优化方向: 优化 backward（gradient accumulation、减少 allreduce 频率）
    → opt_step 高
      → [SOAP_PROFILE] precond 触发？
      → 优化器自身开销
    → parse_loss 高
      → loss 解析 / 字典操作开销（通常 < 0.01s，异常时检查）
```

#### 4.3.3 队列耗尽定界专题

> **详见 `reference/case_studies_index.md` 第四章「队列耗尽定界案例」**

**三种队列问题场景快速对比**:

| 场景 | 队列状态 | Worker 状态 | 训练计算 | 根因 | 优化方向 |
|------|---------|------------|---------|------|---------|
| **案例 A**: 队列写入不及 | `qsize=0, EXHAUSTED=True`<br>`health=STARVED` | `fetch 高, idle 低`<br>Worker 忙碌 | `data_load 高`<br>`train 正常` | Worker 数据处理慢，生产不足 | 优化 transform/pipeline |
| **案例 B**: 训练计算慢导致队列饱和 | `qsize=capacity`<br>`health=OK` | `idle 高, fetch 低`<br>Worker 闲置 | `forward/backward 高`<br>`train >> data_load` | 训练计算慢，主进程消费不及时 | 优化 forward/backward |
| **案例 C**: DDP barrier 反向阻塞 | `qsize=正常`<br>`health=OK` | `idle 极高`<br>Worker 大量闲置 | `train 高`<br>`CROSS-RANK SPIKE ratio 高` | DDP allreduce 阻塞，主进程被其他 rank 拖慢 | 优化 backward/通信 |

**定界检查清单**:

```
□ 队列是否耗尽？ → [QUEUE_DEPTH] EXHAUSTED
□ 队列是否饥饿？ → [PREFETCH HEALTH] health
□ Worker 忙碌还是闲置？ → [WORKER DIAG] fetch vs idle
□ 训练计算慢吗？ → [TRAIN_STEP_PROFILE] forward/backward
□ data_load vs train？ → [STEP] data_load vs train
□ 跨 rank 均衡吗？ → [CROSS-RANK SPIKE] ratio
□ Backward 有 straggler 吗？ → [BACKWARD_BARRIER] gap
```

**关键原则**:

1. **队列耗尽 ≠ Worker 慢** — 需要组合分析 `[WORKER DIAG]` + `[TRAIN_STEP_PROFILE]` 判断根因
2. **Worker idle 高 ≠ 数据侧问题** — 可能是 DDP barrier 反向阻塞，需结合 `[CROSS-RANK SPIKE]` 判断
3. **队列满 ≠ 队列健康** — 队列满且 `health=OK` 说明是训练计算慢（案例 B）

### 4.3 分析报告模板

> **完整模板参见 L3 资源层: `templates/analysis_report_template.py`**

报告分四大块：

```markdown
# 训练性能分析报告

> **分析日期**: {date}
> **训练框架**: {framework}
> **训练机型**: {hardware}
> **分析步数范围**: step {start_step} ~ {end_step}
> **日志来源**: {log_source}
> **Step 数据对比 Excel**: {excel_file_path}

---

## 一、关键结论（Executive Summary）
- 整体性能评估（正常 / 存在瓶颈 / 严重瓶颈）
- 瓶颈阶段定性（数据侧 / 计算侧 / 通信侧）
- Top-3 瓶颈因素排序
- 建议的下一步行动

### 1.4 平均单步耗时对比（来自 Step 数据对比 Excel）

| 指标 | {log1_name} | {log2_name} | 比值 |
|------|-------------|-------------|------|
| 平均 time (s) | {avg_time_log1:.2f} | {avg_time_log2:.2f} | {time_ratio:.4f} |
| 平均 data_time (s) | {avg_dt_log1:.2f} | {avg_dt_log2:.2f} | {dt_ratio:.4f} |
| 平均 memory (MB) | {avg_mem_log1:.0f} | {avg_mem_log2:.0f} | {mem_ratio:.4f} |

> 比值 = log1 / log2，< 1 表示 log1 更快，> 1 表示 log2 更快
> 数据来源: Skill 07「step数据对比工具」生成的 Excel 汇总统计 Sheet

---

## 二、基于 DEBUG 日志的分析过程
### 2.1 基础统计
### 2.2 训练循环层分析
### 2.3 DataLoader 层分析
### 2.4 Worker 层分析
### 2.5 Pipeline/Transform 层分析
### 2.6 计算侧分析（如适用）

## 三、主要原因分析与优化建议
### 3.1 瓶颈 1: [描述]
  - 根因分析
  - 影响量化
  - 优化建议（含预期收益）
### 3.2 瓶颈 2: ...
### 3.3 下一步定位方向（如需更深层分析）
```

**Excel 报表集成说明**:
- 当对比 2 个日志时，必须调用 Skill 07 生成 Excel
- Excel 文件路径附在报告头部 `{excel_file_path}` 位置
- 平均单步耗时数据从 Excel 汇总统计 Sheet 读取，填入 §1.4
- 详细逐 step 数据可在 Excel 中查看（对比 Sheet、明细 Sheet、趋势图）

---

## 五、常见性能问题模式库

> 基于历史 001-017 号文档经验总结
> **队列耗尽定界专题参见 `reference/case_studies_index.md` 第四章**

### 模式 1：队列耗尽 — Worker 生产不足（案例 A）

> **⚠️ 队列耗尽 ≠ Worker 慢**：队列耗尽可能是 Worker 生产不足（本模式），也可能是训练计算慢导致队列饱和（模式 2），还可能是 DDP 通信阻塞（模式 3）。需组合分析定界。

**症状**:
- `[QUEUE_DEPTH]` EXHAUSTED=True, qsize=0
- `[PREFETCH HEALTH]` health=STARVED
- `[DL GET_DATA BLOCKED]` wait > 3s, qsize=0
- `[WORKER DIAG]` fetch 高（如 2.5s）, idle 低（如 0.1s）— Worker 忙碌
- `[WORKER SLOW]` task >> pio — Worker 数据处理慢

**根因**: Worker 数据处理慢（具体是 task pipeline 中某个 transform 慢），生产速度跟不上消费速度，导致队列耗尽。

**定位路径**:
```
[QUEUE_DEPTH] EXHAUSTED=True
  → [PREFETCH HEALTH] health=STARVED
  → [WORKER DIAG] fetch 高, idle 低 → Worker 数据处理慢
  → [WORKER SLOW] task >> pio → 计算密集
  → [WORKER TASK DETAIL] → 哪个 pipeline 慢
  → [LD_TRANSFORMS] → 哪个 transform 慢
  → [IO DETAIL] → 具体 transform 耗时
```

**优化方向**:
- 优化慢 transform 算法（向量化 / 缓存 / 并行）
- 减少不必要的 JSON 文件读取
- 预计算静态数据
- 增加 worker 数（但需注意 CPU 竞争）
- 考虑使用更轻量级的数据处理策略

### 模式 2：队列耗尽 — 训练计算慢导致队列饱和（案例 B）

**症状**:
- `[QUEUE_DEPTH]` qsize=capacity（队列满但不是空）, EXHAUSTED=False
- `[PREFETCH HEALTH]` health=OK（队列不饥饿）
- `[QUEUE PUT SLOW]` blocked > 0.5s, qsize=capacity — Worker 写入被阻塞
- `[WORKER DIAG]` idle 高（如 5.2s）, fetch 低（如 0.3s）— Worker 闲置等待
- `[TRAIN_STEP_PROFILE]` forward/backward 偏高
- `[STEP]` train >> data_load（如 train=8.0s, data_load=0.08s）

**根因**: 训练计算慢（forward/backward 耗时高），主进程消费不及时，队列饱和后 Worker 被阻塞。

**定位路径**:
```
[QUEUE_DEPTH] qsize=capacity, health=OK
  → [QUEUE PUT SLOW] blocked 高 → Worker 写入被阻塞（队列满）
  → [TRAIN_STEP_PROFILE] forward/backward 高 → 训练计算慢
  → [STEP] train >> data_load → 计算侧瓶颈
  → [WORKER DIAG] idle 高, fetch 低 → Worker 闲置等待
  → [FORWARD_HOOK] → 哪个子模块计算量大
```

**优化方向**:
- 优化 forward 计算（减少 backbone/head 计算量、使用更高效的算法）
- 优化 backward 计算（gradient accumulation、减少 allreduce 频率）
- 增大队列容量（prefetch_factor）吸收波动（但这只是缓解，不是根治）
- 考虑使用混合精度训练加速计算
- **注意**：增加 worker 数无效果（瓶颈不在数据生产）

### 模式 3：队列耗尽 — DDP Barrier 反向阻塞（案例 C）

**症状**:
- `[QUEUE_DEPTH]` qsize=正常, EXHAUSTED=False
- `[PREFETCH HEALTH]` health=OK
- `[WORKER DIAG]` idle 极高（如 25s+）, fetch 正常 — Worker 大量闲置
- `[CROSS-RANK SPIKE]` ratio > 1.5 — 跨 rank 不均衡
- `[BACKWARD_BARRIER]` gap > 0.5s, straggler_rank — backward 有 straggler
- `[STEP]` train 高

**根因**: DDP barrier 反向阻塞。Worker 完成数据处理后等待主进程消费，但主进程被 DDP allreduce barrier 阻塞（等待其他 rank）。这不是数据侧问题。

**定位路径**:
```
[QUEUE_DEPTH] qsize=正常, health=OK
  → [WORKER DIAG] idle 极高 → Worker 大量闲置
  → [CROSS-RANK SPIKE] ratio > 1.5 → 跨 rank 不均衡
  → [BACKWARD_BARRIER] gap > 0.5s → backward 有 straggler
  → straggler_rank 固定 → 硬件/die 问题
  → straggler_rank 随机 → 数据切片不均
```

**优化方向**:
- 优化 backward（减少 allreduce 时间）→ 看 `[BACKWARD_SPLIT]`
- 增大队列容量（prefetch_factor）吸收波动
- gradient accumulation 减少 allreduce 频率
- 优化 sampler 数据均衡
- 检查 straggler rank 硬件状态
- **注意**：增加 worker 数无效果（瓶颈不在数据生产）

### 模式 4：DDP Barrier 等待（非队列耗尽场景）

**症状**:
- `[CROSS-RANK SPIKE]` ratio > 2.0
- `[STEP]` 某 rank total 显著低于其他 rank
- 队列状态正常（非耗尽）

**根因**: 某 rank 数据切片不平衡或硬件问题

**定位路径**: `[CROSS-RANK SPIKE]` times 列表 → min rank 对应位置

**优化方向**:
- 优化 sampler 数据均衡
- 检查该 rank 硬件状态
- 调整 DDP bucket_size

### 模式 4：Forward 子模块慢

**症状**:
- `[TRAIN_STEP_PROFILE]` forward 偏高
- `[FORWARD_HOOK]` 某子模块耗时显著（如 backbone / neck / 某 head）
- L3: `[HEAD TIMING]` 某 head 耗时显著（如 perception_head=2.5s）

**根因**: 特定子模块计算量大（如 backbone 特征提取、某 head 密集预测）

**定位路径**:
- L1: `[FORWARD_HOOK]` → 各子模块 forward 耗时 top-5 → 定位最慢模块
- L3: `[HEAD TIMING]` → 各 head forward 耗时 → 定位最慢 head
- L3: `[HEAD HOOK]` → 各 head 子模块耗时（如 mapformer=0.4s centerline=0.3s）

**优化方向**:
- 减少输入数据复杂度（如 max_dn_gt cap）
- 优化子模块算法
- 检查 NPU kernel 缓存命中
- L3: 针对最慢 head 优化其 forward 逻辑或子模块

### 模式 4a：Head 级训练耗时不均衡（L3 专属）

**症状**:
- `[TRAIN_STEP_PROFILE]` forward 偏高
- `[HEAD TIMING]` 某 head 耗时显著高于其他 head（如 perception_head=2.5s vs pnp_model=0.3s）
- `[HEAD HOOK]` head 内部某子模块耗时突出（如 mapformer=1.8s vs centerline=0.3s）

**根因**:
- 特定 head 计算量大（如 perception_head 包含多个子 head）
- head 内部某子模块算法复杂（如 mapformer 的 cross-attention）
- head 输入数据复杂度高（如大量 bbox/lane 标注）

**定位路径**:
`[HEAD TIMING]` → 定位最慢 head
→ `[HEAD HOOK]` → 定位 head 内最慢子模块
→ 分析该子模块的输入数据复杂度
→ 优化算法或减少输入复杂度

**优化方向**:
- 优化最慢子模块的算法（如向量化、缓存、剪枝）
- 减少 head 输入数据复杂度（如 cap max 标注数量）
- 考虑 head 间并行计算（如多流）
- 检查是否有冗余计算（如重复特征提取）

### 模式 4b：Backward DDP 通信慢（多机场景）

**症状**:
- `[TRAIN_STEP_PROFILE]` backward 偏高
- `[BACKWARD_SPLIT]` allreduce_tail > 1.0s（1 机 ≈ 0，多机显著）
- `[BACKWARD_BARRIER]` gap > 0.5s，存在 straggler_rank

**根因**:
- cross-host allreduce 通信瓶颈
- 或特定 rank 硬件问题（straggler_rank 固定）
- 或数据切片不均（straggler_rank 随机）

**定位路径**:
`[BACKWARD_SPLIT]` → 确认 allreduce_tail 是否显著
→ `[BACKWARD_BARRIER]` → 确认跨 rank 均衡性
→ straggler_rank 是否固定 → 区分硬件 vs 数据问题

**优化方向**:
- gradient accumulation 减少 allreduce 频率
- `static_graph=True` 减少 find_unused_parameters 开销
- 优化 sampler 数据均衡
- 检查 straggler rank 硬件状态

### 模式 4c：梯度异常 / clip_grad 触发

**症状**:
- `[TRAIN_STEP_PROFILE]` backward 周期性偏高
- `[GRAD_NORM]` clipped=YES，grad_norm > threshold
- 可能伴随 loss spike

**根因**:
- 训练不稳定，梯度爆炸触发 clip_grad
- clip_grad 计算引入额外开销（全参数 norm 计算）

**定位路径**:
`[GRAD_NORM]` → 确认 clip 触发频率
→ 检查对应步的 loss 是否异常
→ 检查数据是否有异常样本

**优化方向**:
- 调整 learning rate / warmup 策略
- 检查数据质量（异常标注）
- 增大 clip_grad threshold（如确认安全）
- 使用 AMP 混合精度稳定训练

### 模式 5：磁盘 IO 瓶颈

**症状**:
- `[WORKER SLOW]` pio > 3s
- `[DL GET_DATA BLOCKED]` wait > 5s, qsize=0

**根因**: 图片/标注文件读取慢（NFS / 机械硬盘）

**优化方向**:
- 迁移数据到 SSD / NVMe
- 预加载数据到内存
- 增加本地缓存层

### 模式 6：优化器周期性慢步

**症状**:
- 每 N 步出现一次慢步
- `[SOAP_PROFILE]` is_precond=YES 与慢步对齐

**根因**: SOAP preconditioner QR 分解（每 precondition_frequency 步触发）

**优化方向**:
- 增大 precondition_frequency
- 使用更高效的特征分解算法
- 考虑切换到 AdamW

### 模式 7：Worker Idle — DDP Barrier 反向阻塞

**症状**:
- `[WORKER DIAG]` idle 高（avg 25s+，max 150s+）
- `[WORKER DIAG]` fetch 正常，put ≈ 0
- `[PREFETCH HEALTH]` health=OK（队列未满）
- `[STEP]` data_load 偶尔偏高

**根因**:
Worker 完成数据处理后等待主进程消费，但主进程被 DDP allreduce barrier 阻塞，
无法及时从队列取数据。Worker idle 时间 ≈ 主进程 DDP 等待时间。
这是 DDP 训练中的固有现象，非数据侧问题。

**定位路径**:
`[WORKER DIAG]` idle 高
→ 确认 fetch 正常（排除 worker 数据处理慢）
→ 确认 put ≈ 0（排除队列背压）
→ 确认 health=OK（排除队列饥饿）
→ 结论: DDP barrier 反向阻塞，需从计算侧优化

**优化方向**:
- 优化 backward（减少 allreduce 时间）→ [BACKWARD_SPLIT] [BACKWARD_BARRIER]
- 增大队列容量（prefetch_factor）吸收波动
- gradient accumulation 减少 allreduce 频率
- 注意: 此模式下增加 worker 数无效果（瓶颈不在数据生产）

---

## 七、注意事项与最佳实践

### 7.1 性能影响控制

| 措施 | 说明 |
|------|------|
| 采样步打印 | 每 N 步打印一次（如 N=10），非采样步零开销 |
| rank 0 打印 | 避免 N 个 rank 同时打印造成日志爆炸 |
| 延迟 import | `import time/dist` 放在函数内部 |
| 条件 sync | 仅在采样步插入 synchronize |
| try-except 保护 | 诊断代码异常不影响训练 |

### 7.2 NPU 特殊注意事项

| 注意项 | 说明 |
|--------|------|
| 同步函数 | 使用 `torch.npu.synchronize()` 而非 `torch.cuda.synchronize()` |
| 异步流水线 | NPU 有异步流水线，过多 sync 会破坏性能 |
| ACLNN 缓存 | `ACLNN_CACHE_LIMIT` 环境影响 kernel 编译缓存 |
| 绑核策略 | `FIX_CORE_BY_ENV` 环境变量控制 CPU 绑核 |
| register_comm_hook | NPU 可能不支持，需 try-except 保护 |
| forward_hook | NPU 异步流水线可能不兼容，需谨慎使用 |
| **框架文件覆盖** | NPU plugin 可能 cp 覆盖 worker.py/fetch.py 等。monkey-patch 必须在 cp 之后执行。调用 `check_npu_override()` 检测 |

### 7.3 日志量控制

| 日志标签 | 默认触发频率 | 控制参数 |
|----------|-------------|----------|
| `[STEP]` | 每步 | 无法关闭（核心日志） |
| `[TRAIN_STEP_PROFILE]` | 每 10 步 / 慢步 | `SAMPLE_INTERVAL` / `SLOW_THRESHOLD` |
| `[DL GET_DATA BLOCKED]` | wait > 3s | `BLOCKED_THRESHOLD` |
| `[WORKER SLOW]` | total > 3s | `WORKER_SLOW_THRESHOLD` |
| `[WORKER TASK DETAIL]` | task > 4s | `TASK_DETAIL_THRESHOLD` |
| `[IO DETAIL]` | transform > 1s，最多 30 次 | `_slow_log_count < 30` |
| `[PARSE_LABEL]` | total > 0.5s，最多 100 次 | `PARSE_LABEL_THRESHOLD` |

---

## 八、输入模板（标准提问模板）

### 模板 A：全流程（Phase 1-4）

```
请帮我执行 DEBUG 日志定位与优化，全流程：

## 基本信息
- 训练框架: mmengine
- 训练机型: 560T (昇腾 NPU)
- 代码路径: /home/user/model_factory/

## SSH 连接信息
- 地址: user@10.x.x.x
- 端口: 22
- 认证: 密码 xxxxxx

## 启动信息
- 启动脚本: tools/dist_train.sh
- 配置文件: configs/task/model/model.py
- 启动命令: bash tools/dist_train.sh configs/task/model/model.py 8
- 日志输出路径: /home/user/model_factory/workdir/output/
- 训练步数: 200

## 关键代码路径（如已知）
- 训练循环: engine/loops/train_loop.py
- 模型定义: project/models/detectors/perception_onemodel/perception_onemodel.py
- Dataset: datasets/main_dataset/dataset.py
- Model Wrapper: models/wrapper/distributed.py
- Worker: npu_plugin/bind_core_opt/worker.py
- Fetcher: npu_plugin/bind_core_opt/fetch.py

## 特殊要求
- [如有]: 重点关注 ld_data_pipeline 的性能
- [如有]: 之前分析发现 filter_process 是瓶颈，请验证
```

### 模板 B：仅日志分析（Phase 4）

```
请帮我分析训练日志的性能瓶颈：

## 日志路径
- 本地日志文件: ./workdir/output/train.log
- Worker 日志: ./workdir/output/worker-*.log

## 训练信息
- 框架: mmengine
- 机型: 560T
- 训练步数: 200

## 已知信息
- 平均 step 耗时约 13s
- 偶尔出现周期性冲高

## 分析要求
- 请基于 DEBUG 日志标签进行分析
- 输出标准分析报告（关键结论 + 分析过程 + 优化建议）
```

### 模板 C：仅注入日志（Phase 1-2，v3.0 零侵入方式）

```
请帮我在新的训练工程中注入 DEBUG 日志：

## 工程信息
- 训练框架: mmengine
- 代码路径: /home/user/new_project/

## 机型信息
- 机型: 752T (昇腾 NPU)

## 日志要求
- 日志级别: L2（默认，含 Dataset/Compose 业务层日志）
- 覆盖训练循环、DataLoader、Worker、Pipeline 四个层级
- 使用零侵入方式（hook/monkey-patch），不修改任何原代码

## 注入方式（v3.0）
1. 将 templates/ 下的 6 个文件复制到工程目录
2. 在训练启动脚本中添加:
   import inject_debug_hooks
   inject_debug_hooks.inject_all()
3. 完成！无需修改任何其他文件
```

---

## 九、Skill 核心参数清单

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `debug_log_level` | `L2` | **日志分级**: `L1`=仅框架层（monkey-patch），`L2`=框架层+业务层（默认），`L3`=含 Head 计时 |
| `DEBUG_LOG_LEVEL` | `L2` | 环境变量，同 debug_log_level |
| `DEBUG_SAMPLE_INTERVAL` | `10` | 环境变量，采样步间隔 |
| `DEBUG_SLOW_THRESHOLD` | `6.0` | 环境变量，慢步触发阈值（秒） |
| `DEBUG_WORKER_SLOW_THRESHOLD` | `3.0` | 环境变量，Worker 慢触发阈值（秒） |
| `framework` | `mmengine` | 训练框架 |
| `hardware` | `560T` | 训练机型（560T/752T/910B/A100/H100） |
| `train_steps` | `200` | 训练步数 |
| `warmup_skip_steps` | `10` | 预热跳过步数（前 N 步不参与统计分析） |
| `sample_interval` | `10` | 采样步间隔（每 N 步详细打印） |
| `slow_threshold` | `6.0s` | 慢步触发阈值 |
| `worker_slow_threshold` | `3.0s` | Worker 慢触发阈值 |
| `task_detail_threshold` | `4.0s` | Task detail 触发阈值 |
| `blocked_threshold` | `3.0s` | DataLoader 阻塞触发阈值 |
| `queue_put_threshold` | `0.5s` | Queue put 慢触发阈值 |
| `parse_label_threshold` | `0.5s` | Parse label 触发阈值 |
| `max_io_detail_count` | `30` | IO DETAIL 最大打印次数 |
| `max_parse_label_count` | `100` | PARSE_LABEL 最大打印次数 |
| `cross_rank_spike_ratio` | `1.3` | 跨 rank 不均衡触发比值 |
| `head_timing_threshold` | `3.0s` | Head 计时触发阈值（L3） |
| `head_timing_interval` | `10` | Head 计时打印间隔（每 N 步，L3） |
| `ssh_port` | `22` | SSH 端口 |
| `log_level` | `INFO` | 日志级别 |

---

## 十、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| **统一注入入口** | `templates/inject_debug_hooks.py` | ✅ 已有 | 训练启动时 import |
| 训练循环日志模板 | `templates/train_loop_debug.py` | ✅ 已有 | 被 inject_debug_hooks 调用 |
| train_step 日志模板 | `templates/train_step_debug.py` | ✅ 已有 | 被 inject_debug_hooks 调用 |
| Worker/Fetcher 日志模板 | `templates/fetch_worker_debug.py` | ✅ 已有 | 被 inject_debug_hooks 调用 |
| Dataset 日志模板 | `templates/dataset_debug.py` | ✅ 已有 | 被 inject_debug_hooks 调用 |
| **Head 计时日志模板** | `templates/head_timing_debug.py` | ✅ 已有 | 被 inject_debug_hooks 调用 |
| 分析报告模板 | `templates/analysis_report_template.py` | ✅ 已有 | Phase 4 生成分析报告时 |
| DEBUG 日志解析脚本 | `scripts/parse_debug_log.py` | ✅ 已有 | Phase 4 解析 DEBUG 标签时 |
| 案例集索引 | `reference/case_studies_index.md` | ✅ 已有 | Phase 4 匹配历史案例时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/log_analysis_skill/` | ✅ 已有 | Phase 4 生成 Step 对比 Excel 时 |
| **Skill 01** | `skill/01-cpu-core-binding/` | ✅ 已有 | 绑核优化场景 |

### 历史文档参考

| 文档 | 路径 | 内容 |
|------|------|------|
| 38 号文档 | `workdir/38_训练日志关键标签字段说明手册.md` | 所有 DEBUG 日志标签的完整说明 |
| 39 号文档 | `workdir/39_训练性能瓶颈快速定界指南.md` | 性能定界决策树 & 快速诊断 |
| 001-017 号文档 | `workdir/001_*.md` ~ `workdir/017_*.md` | 历史分析案例 |
