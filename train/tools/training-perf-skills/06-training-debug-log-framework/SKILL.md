---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "训练DEBUG日志框架"
description: |
  面向 CV 大模型训练（mmengine/MMDetection3D 体系，NPU/GPU 环境）的性能诊断与迭代优化 Skill。
  独立的基础 Skill，可在任何训练工程中注入 DEBUG 日志并分析性能瓶颈，无需依赖其他 Skill。
  覆盖五个阶段：
    Phase 1 - 提取通用 DEBUG 日志代码，合入新工程
    Phase 2 - 基于用户新工程代码适配并注入 DEBUG 日志
    Phase 3 - SSH 连接 NPU/GPU 环境，执行训练至指定步数，取回日志
    Phase 4 - 基于训练日志进行性能瓶颈分析，输出诊断报告（可选集成 Skill 07 生成 Excel）
    Phase 5 - 基于分析结论自动修改代码优化，重复 Phase 3-4 迭代验证
  其他 Skill 可基于本 Skill 扩展：
    - Skill 01「CPU绑核」在 Phase 2 中集成 DEBUG 日志注入
    - Skill 07「step数据对比工具」在 Phase 4 中被调用生成对比 Excel
keywords:
  - 训练性能
  - DEBUG日志
  - 性能定界
  - mmengine
  - NPU
  - 昇腾
  - GPU
  - DataLoader
  - Worker
  - forward
  - backward
  - DDP
  - 数据加载
  - 队列监控
  - pipeline优化
  - 迭代优化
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
  - NPU训练
  - 昇腾训练
  - 训练定界
  - 训练日志分析
  - 瓶颈定位
  - 训练DEBUG日志框架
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
  - bottleneck localization
  - training log analysis
  - training profiling
  - performance debugging
version: "1.0.0"
author: "Performance Engineering Team"
last_updated: "2026-09-03"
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

# DEBUG 日志定位与优化 — 操作手册

> **Skill 版本**: 1.0.0
> **适用场景**: CV 大模型（BEV 感知、3D 目标检测、车道线检测等多任务训练）
> **核心能力**: 通用 DEBUG 日志注入 → 远程训练执行 → 性能瓶颈分析 → 代码优化迭代

> **定位**: **独立的基础 Skill**。可在任何 mmengine/PyTorch 训练工程中直接注入 DEBUG 日志、
> 分析性能瓶颈、输出诊断报告。无需依赖其他 Skill 即可完整运行。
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
│                   训练DEBUG日志框架 — 五阶段流程                      │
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
│    └─ 启动训练至指定步数（默认 300 步）                                    │
│    └─ 终止训练，取回训练日志到本地                                        │
│    └─ 输出: 本地训练日志文件                                              │
│                              ↓                                       │
│  Phase 4: 训练日志性能分析                                               │
│    └─ 解析 DEBUG 日志，提取关键指标                                       │
│    └─ 按定界决策树逐层分析                                                │
│    └─ 调用 Skill 07 生成 Step 数据对比 Excel                             │
│    └─ 输出: 性能分析报告（关键结论 + 分析过程 + 优化建议 + Excel 路径）     │
│                              ↓                                       │
│  Phase 5: 代码优化 & 迭代验证（可选）                                      │
│    └─ 基于 Phase 4 优化建议，自动修改代码                                   │
│    └─ 重复 Phase 3-4 验证优化效果                                        │
│    └─ 输出: 优化前后对比报告                                              │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 一、Phase 1：提取通用 DEBUG 日志代码

### 1.1 设计原则

1. **通用性**: 日志代码不依赖特定业务逻辑，通过 monkey-patch / hook 机制注入，不侵入用户业务代码
2. **低侵入**: 非采样步零开销（不注册 hook、不插入 sync）
3. **少同步**: 尽量仅在 rank 0 + 采样步插入 `synchronize`，避免破坏 NPU/GPU 异步流水线
4. **分层覆盖**: 覆盖 5 个关键层级——训练循环、DataLoader、Worker、Pipeline、优化器
5. **自适应**: 自动检测 NPU/CUDA 环境，选择对应的同步原语

### 1.2 日志分级体系（L1 框架层 / L2 业务层）

> **默认级别**: L2（全覆盖）。用户可在部署时选择 L1 或 L2。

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
│  L2 业务层日志（用户业务代码，需修改 Dataset / Compose）                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ ⑦ Dataset     [WORKER SLOW] [WORKER TASK DETAIL] [DATA INFO]      │   │
│  │ ⑧ Compose     [IO DETAIL] [LD_TRANSFORMS]                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**分级说明**:

| 级别 | 定义 | 注入方式 | 需改动文件 | 能定界范围 |
|------|------|----------|-----------|-----------|
| **L1 框架层** | 仅 monkey-patch PyTorch / mmengine 内部代码 | 替换类 / monkey-patch 方法 | 训练启动入口文件 1 处 | 训练循环 → DataLoader → Worker → TrainStep → forward/backward |
| **L2 业务层**（默认） | L1 + 修改用户 Dataset / Compose 业务代码 | L1 + 修改 Dataset 类 + 替换 Compose | L1 + Dataset 文件 + Compose 引用处 | L1 + Pipeline 每个 transform → 具体业务函数 |

**部署配置**:
```python
# 在训练入口文件或环境变量中配置
DEBUG_LOG_LEVEL = "L2"  # "L1" = 仅框架层, "L2" = 框架层 + 业务层（默认）
```

### 1.3 日志注入点总览（按分级分组）

#### L1 框架层 — PyTorch / mmengine 框架代码（monkey-patch 注入）

| 层级 | 注入点 | 日志标签 | 注入方式 | 代码模板 | 覆盖风险 |
|------|--------|----------|----------|----------|----------|
| 训练循环 | `TrainLoop.run_iter()` 或 **自定义 Loop.run_iter()** | `[STEP]` `[CROSS-RANK SPIKE]` | monkey-patch 或 **直接注入自定义文件** | `templates/train_loop_debug.py` | ⚠️ 自定义 Loop 需检测 |
| 训练循环 | `SyncBatchNorm.forward` | `[SBN SLOW]` | `register_forward_hook` | 同上 | ⚠️ 可能被覆盖 |
| 队列监控 | `Queue.put/get` | `[QUEUE PUT SLOW]` `[QUEUE GET SLOW]` | monkey-patch `multiprocessing.Queue` | 同上 | 低 |
| 队列监控 | `TrainLoop.run_epoch()` 或 **自定义 Loop.run_epoch()** | `[PREFETCH HEALTH]` `[QUEUE_DEPTH]` `[EPOCH QUEUE SUMMARY]` | monkey-patch 或 **直接注入自定义文件** | 同上 | ⚠️ 自定义 Loop 需检测 |
| DataLoader | `_MultiProcessingDataLoaderIter` | `[DL GET_DATA BLOCKED]` `[DL NEXT_DATA]` | monkey-patch 内部方法 | 同上 | 低 |
| TrainStep | `MMDistributedDataParallel.train_step` | `[TRAIN_STEP_PROFILE]` `[MOD_DIAG]` | monkey-patch `train_step` | `templates/train_step_debug.py` | 低 |
| **Forward 子模块** | 模型子模块 `forward()` | **`[FORWARD_HOOK]`** | `register_forward_hook` on `named_modules()` | 同上 | 低 |
| **Backward 拆分** | `optim_wrapper.backward()` | **`[BACKWARD_SPLIT]`** | `register_post_accumulate_grad_hook` | 同上 | 低 |
| **梯度范数** | 全参数 grad | **`[GRAD_NORM]`** | backward 后计算 `grad.data.norm(2)` | 同上 | 低 |
| **Backward 跨 rank** | `dist.all_gather` | **`[BACKWARD_BARRIER]`** | backward 后 all_gather 各 rank backward 耗时 | 同上 | 低 |
| Worker | `_worker_loop` | `[WORKER DIAG]` `[WORKER SUMMARY]` | monkey-patch / 修改覆盖文件 | `templates/fetch_worker_debug.py` | ⚠️ **高**（NPU 必覆盖） |
| Fetcher | `_MapDatasetFetcher.fetch` | `[FETCH BATCH]` `[FETCH SAMPLE SLOW]` `[FETCH COLLATE SLOW]` | 替换 Fetcher 类 / 修改覆盖文件 | 同上 | ⚠️ **高**（NPU 必覆盖） |

> **覆盖风险说明**: ⚠️ 标记的注入点在 NPU 环境中通常会被业务工程的文件覆盖（如 `qr_npu_plugin/bind_core_opt/worker.py` 覆盖 `torch/utils/data/_utils/worker.py`）。
> 加日志时 **必须先检测覆盖关系**（见 §2.2.4），在业务覆盖文件中加日志，否则日志会在启动时被 cp 覆盖丢失。

> **自定义训练循环说明**: 当业务工程自定义了训练循环（如 `CustomTrainLoop(BaseLoop)`），训练循环层日志需直接注入到自定义文件中（见 §2.2.5），而非 monkey-patch mmengine TrainLoop。这属于 L1 框架层日志。

#### L2 业务层 — 用户业务代码（L1 基础上额外注入）

| 层级 | 注入点 | 日志标签 | 注入方式 | 代码模板 |
|------|--------|----------|----------|----------|
| Dataset | `Dataset.__getitem__()` | `[WORKER SLOW]` `[WORKER TASK DETAIL]` `[WORKER DATA INFO]` | 修改用户 Dataset 类 | `templates/dataset_debug.py` |
| Compose | `Compose.__call__()` | `[IO DETAIL]` `[LD_TRANSFORMS]` | 替换 Compose → `TimedCompose` | 同上 |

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
  ✅ Forward 各 head 耗时 → [FORWARD_TASK]（若模型有多 head 结构）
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

| 模板文件 | 内容 | 日志级别 | 注入目标 |
|----------|------|----------|----------|
| `templates/train_loop_debug.py` | 训练循环 monkey-patch：`[STEP]` `[CROSS-RANK SPIKE]` `[SBN SLOW]` 队列监控 | L1 | `CustomTrainLoop` 或 mmengine `TrainLoop` |
| `templates/train_step_debug.py` | train_step monkey-patch：`[TRAIN_STEP_PROFILE]` `[MOD_DIAG]` forward/backward 分解 | L1 | `MMDistributedDataParallel` |
| `templates/fetch_worker_debug.py` | Fetcher + Worker 计时：`[FETCH *]` `[WORKER DIAG]` | L1 | `_MapDatasetFetcher` + `_worker_loop` |
| `templates/dataset_debug.py` | Dataset getitem 计时 + Compose 替换：`[WORKER SLOW]` `[IO DETAIL]` | L2 | 用户 Dataset 类 + Compose |
| `templates/analysis_report_template.py` | 分析报告模板（含 Excel 路径和 Step 数据对比字段） | — | 输出阶段 |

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
| 框架文件覆盖目录 | ⚠️ | 如 `qr_npu_plugin/bind_core_opt/`（NPU 环境常覆盖 worker.py/fetch.py/syncbatchnorm.py 等） |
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
       常见目录: qr_npu_plugin/bind_core_opt/, custom_npu_plugin/

    ③ 记录覆盖映射关系:
       框架文件                          ← 业务覆盖文件
       torch/utils/data/_utils/worker.py ← qr_npu_plugin/bind_core_opt/worker.py
       torch/utils/data/_utils/fetch.py  ← qr_npu_plugin/bind_core_opt/fetch.py
       torch/utils/data/_utils/pin_memory.py ← qr_npu_plugin/bind_core_opt/pin_memory.py
       torch/nn/modules/batchnorm.py     ← qr_npu_plugin/bind_core_opt/batchnorm.py
       torch_npu/utils/syncbatchnorm.py  ← qr_npu_plugin/bind_core_opt/syncbatchnorm.py
       torch/distributed/elastic/agent/server/local_elastic_agent.py
                                         ← qr_npu_plugin/bind_core_opt/local_elastic_agent.py

  覆盖检测结果用途:
    → L1 日志注入时，针对被覆盖的框架文件，必须在业务覆盖文件中加日志
    → 例: Worker/Fetcher 日志 → 加到 qr_npu_plugin/bind_core_opt/worker.py 和 fetch.py
    → 例: SBN 日志 → 加到 qr_npu_plugin/bind_core_opt/syncbatchnorm.py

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

  自定义 Loop 日志注入方式:
    → 直接在自定义 Loop 文件中添加日志代码（非 monkey-patch）
    → 属于 L1 框架层日志（因为 TrainLoop 本身是框架级组件）
    → 模板参考: templates/train_loop_debug.py（需适配到自定义 Loop 结构）

  实际案例（当前工程）:
    文件: engine/loops/train_loop.py
    类:   CustomTrainLoop(BaseLoop) — 自定义训练循环
    注入的日志:
      - run_iter()  → [STEP] [CROSS-RANK SPIKE]（直接在方法内计时）
      - run_epoch() → [PREFETCH HEALTH] [QUEUE_DEPTH] [QUEUE STATE] [QUEUE TREND]
      - __init__()  → _enable_queue_monitoring() _enable_dataloader_iter_monitoring()
      - run()       → _register_sbn_hooks()
```

### 2.3 注入执行流程

```
═══════════════════════════════════════════════════════════
 L1 框架层日志（必选，任何训练工程均可部署）
═══════════════════════════════════════════════════════════

1. 备份原始文件
   git stash 或 cp xxx.py xxx.py.bak

2. 注入训练循环日志（L1）
   ⚠️ 先检查步骤 2.2.5 的自定义 Loop 检测结果：

   【情况 A: 标准 mmengine TrainLoop】
   在训练循环文件中添加：
   - _enable_queue_monitoring() → Queue put/get 监控
   - _enable_dataloader_iter_monitoring() → DataLoader 内部监控
   - run_epoch 内添加队列状态打印
   - run_iter 内添加 [STEP] [CROSS-RANK SPIKE]
   - _register_sbn_hooks() → SyncBatchNorm 监控

   【情况 B: 自定义训练循环（如 CustomTrainLoop）】
   在自定义 Loop 文件中直接添加（非 monkey-patch）：
   - 在自定义 Loop 类中定义 _enable_queue_monitoring() 等方法
   - 在 run() 入口调用 _register_sbn_hooks()
   - 在 run_epoch() 内部添加 [PREFETCH HEALTH] [QUEUE_DEPTH] 打印
   - 在 run_iter() 中 model.train_step() 前后插入计时 → [STEP] [CROSS-RANK SPIKE]
   - 适配要点: 需根据自定义 Loop 的实际方法名和结构适配注入位置

3. 注入 train_step 日志（L1）
   在 model wrapper 文件中添加：
   - monkey-patch MMDistributedDataParallel.train_step
   - 添加 [TRAIN_STEP_PROFILE] 计时（preproc/forward/parse_loss/backward/opt_step/zero_grad）
   - 添加 [MOD_DIAG] 模型结构诊断（首次运行）
   - 增强标签（按需开启）:
     - [FORWARD_HOOK] — forward 子模块耗时分解（register_forward_hook）
     - [BACKWARD_SPLIT] — backward 拆分为 autograd vs allreduce_tail
     - [GRAD_NORM] — backward 后梯度范数，检测 clip_grad 触发
     - [BACKWARD_BARRIER] — all_gather 各 rank backward 耗时，检测 straggler

4. 注入 Worker/Fetcher 日志（L1）
   ⚠️ 先检查步骤 2.2.4 的覆盖检测结果：
   - 若项目有框架覆盖（如 NPU plugin 重写了 worker.py/fetch.py）：
     → 在业务覆盖文件中加日志（如 qr_npu_plugin/bind_core_opt/worker.py）
   - 若无覆盖：
     → monkey-patch PyTorch 原生 _worker_loop / _MapDatasetFetcher
   Worker 循环添加 [WORKER DIAG] [WORKER SUMMARY]
   Fetcher 添加 [FETCH BATCH] [FETCH SAMPLE SLOW] [FETCH COLLATE SLOW]

═══════════════════════════════════════════════════════════
 L2 业务层日志（默认开启，需修改业务代码；可选关闭）
═══════════════════════════════════════════════════════════

5. 注入 Dataset 日志（L2）
   修改 Dataset 类：
   - getitem 添加 [WORKER SLOW] [WORKER TASK DETAIL] [WORKER DATA INFO]
   - 替换 Compose 为 TimedCompose（添加 [IO DETAIL] [LD_TRANSFORMS]）

═══════════════════════════════════════════════════════════
 通用收尾
═══════════════════════════════════════════════════════════

6. 验证修改
   - 语法检查：python -c "import xxx"
   - 小步测试：跑 5 步确认无报错
```

### 2.4 注入原则

1. **monkey-patch 优先**: 通过 monkey-patch 注入，不修改原始函数签名和调用方式
2. **import 内嵌**: 所有 `import time/dist/os` 放在函数内部，避免污染模块级 import
3. **rank 0 打印**: 除非特别需要（如 Worker 侧日志），只在 rank 0 打印
4. **采样步控制**: 非采样步不插入 sync，保持原有 sync 次数不变
5. **异常安全**: 所有诊断代码用 try-except 包裹，不影响训练正常进行
6. **环境自适应**: 自动检测 NPU/CUDA，选择对应同步函数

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
| 训练步数 | ⚠️ | 默认 300 步 |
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

# 步骤 6: 达到指定步数后终止训练
# 方法 A: 通过 PID 终止
kill -SIGINT <pid>  # 优雅终止
# 方法 B: 通过 pkill
pkill -f "dist_train.sh"

# 步骤 7: 取回日志到本地
scp user@host:/path/to/workdir/train.log ./local_path/
scp -r user@host:/path/to/workdir/logs/ ./local_path/logs/
```

### 3.3 训练终止策略

| 策略 | 触发条件 | 实现方式 |
|------|----------|----------|
| 步数达标 | 达到目标步数（默认 300） | `grep "[STEP]" log \| wc -l >= 300` → `kill -SIGINT` |
| 超时终止 | 超过最大等待时间 | `timeout 7200 bash train.sh` |
| 异常终止 | 训练报错 / loss NaN | `grep -i "error\|nan\|exception" log` → 终止 |
| 手动终止 | 用户主动中断 | `Ctrl+C` → `kill -SIGINT` |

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

#### 第一层：数据侧 vs 计算侧

```
看 [STEP] 日志:
  data_load >> 1s  →  【数据侧问题】→ 进入 4.3.1
  train >> 正常     →  【计算侧问题】→ 进入 4.3.2
  after >> 0.1s    →  【Hook/日志开销】
  total 周期性高    →  看 [CROSS-RANK SPIKE] ratio
```

#### 4.3.1 数据侧下钻路径

```
[STEP] data_load 高
  → [PREFETCH HEALTH] health=STARVED?
    → YES → 队列饥饿，worker 生产不足
      → [QUEUE_DEPTH] EXHAUSTED=True?
        → YES → worker 生产跟不上消费
        → NO  → 队列容量不足（prefetch_factor 过小）
    → NO → health=OK，data_load 高可能是首次等待
  → [DL GET_DATA BLOCKED] wait > 5s + qsize=0?
    → YES → 队列耗尽，确认 worker 慢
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
    → idle 高 → DDP barrier 反向阻塞
      （worker 完成工作后等待主进程消费，主进程被 DDP allreduce 阻塞）
      → 非数据侧问题，应看计算侧 [BACKWARD_BARRIER]
    → put 高 → 队列满，put 被阻塞
      → 同 Queue 满载背压（模式 2）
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
    → opt_step 高
      → [SOAP_PROFILE] precond 触发？
      → 优化器自身开销
    → parse_loss 高
      → loss 解析 / 字典操作开销（通常 < 0.01s，异常时检查）
```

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

## 五、Phase 5：代码优化 & 迭代验证

### 5.1 优化类型与对应操作

| 优化类型 | 操作 | 涉及文件 |
|----------|------|----------|
| 数据 pipeline 优化 | 修改 Dataset/Transform 代码 | `main_dataset.py` 等 |
| DataLoader 参数调优 | 修改配置中 num_workers/prefetch_factor | 配置文件 |
| 计算图优化 | 修改模型 forward 逻辑 | 模型定义文件 |
| DDP 通信优化 | 修改 DDP 参数（bucket_size/find_unused 等） | 训练配置 |
| 优化器优化 | 修改优化器参数或替换 | 配置文件 / 优化器代码 |
| NPU/GPU 特定优化 | 修改环境变量 / 绑核策略 | 启动脚本 |

### 5.2 迭代验证流程

```
1. 基于 Phase 4 分析结论，确定优化方案
2. SSH 连接远程环境
3. 修改代码（自动 or 手动）
4. 重新启动训练（Phase 3）
5. 取回新日志
6. 重新分析（Phase 4）
7. 对比优化前后指标
8. 输出对比报告
```

### 5.3 对比报告模板

```markdown
# 优化前后对比报告

## 优化内容
- 修改文件: xxx.py
- 修改内容: [描述]

## 关键指标对比
| 指标 | 优化前 | 优化后 | 变化 |
|------|--------|--------|------|
| 平均 step 耗时 | X.XXs | X.XXs | -XX% |
| 平均 data_load | X.XXs | X.XXs | -XX% |
| 平均 train | X.XXs | X.XXs | -XX% |
| 慢步占比 | XX% | XX% | -XX% |
| 队列饥饿次数 | XX | XX | -XX% |

## 结论
- 优化是否有效
- 是否达到预期效果
- 是否有副作用
- 下一步建议
```

---

## 六、常见性能问题模式库

> 基于历史 001-017 号文档经验总结

### 模式 1：Worker 数据加载慢（最常见）

**症状**:
- `[STEP]` data_load 持续 > 1s
- `[PREFETCH HEALTH]` health=STARVED
- `[WORKER SLOW]` task >> pio

**根因**: task pipeline（如 ld_data_pipeline）中某个 transform 慢

**定位路径**: `[WORKER TASK DETAIL]` → `[LD_TRANSFORMS]` → `[PARSE_LABEL]` → `filter_process`

**优化方向**:
- 优化 filter_process 算法（向量化 / 缓存 / 并行）
- 减少不必要的 JSON 文件读取
- 预计算静态数据

### 模式 2：Queue 满载背压

**症状**:
- `[QUEUE PUT SLOW]` blocked > 0.5s（worker pid）
- `[QUEUE_DEPTH]` EXHAUSTED=True
- `[WORKER DIAG]` put > 0.3s

**根因**: 主进程消费不及时（train 慢），导致队列满，worker put 被阻塞

**定位路径**: `[TRAIN_STEP_PROFILE]` → forward/backward 偏高

**优化方向**:
- 优化 forward 计算
- 增加 queue 容量（prefetch_factor）
- 减少 worker 数（降低竞争）

### 模式 3：DDP Barrier 等待

**症状**:
- `[CROSS-RANK SPIKE]` ratio > 2.0
- `[STEP]` 某 rank total 显著低于其他 rank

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
- L2: `[FORWARD_TASK]` 某 head 耗时显著

**根因**: 特定子模块计算量大（如 backbone 特征提取、某 head 密集预测）

**定位路径**:
- L1: `[FORWARD_HOOK]` → 各子模块 forward 耗时 top-5 → 定位最慢模块
- L2: `[FORWARD_TASK]` → 各 head loss 分解

**优化方向**:
- 减少输入数据复杂度（如 max_dn_gt cap）
- 优化子模块算法
- 检查 NPU kernel 缓存命中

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
- 训练步数: 300

## 关键代码路径（如已知）
- 训练循环: engine/loops/train_loop.py
- 模型定义: project/models/detectors/perception_onemodel/perception_onemodel.py
- Dataset: datasets/main_dataset/dataset.py
- Model Wrapper: models/wrapper/distributed.py
- Worker: qr_npu_plugin/bind_core_opt/worker.py
- Fetcher: qr_npu_plugin/bind_core_opt/fetch.py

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
- 训练步数: 300

## 已知信息
- 平均 step 耗时约 13s
- 偶尔出现周期性冲高

## 分析要求
- 请基于 DEBUG 日志标签进行分析
- 输出标准分析报告（关键结论 + 分析过程 + 优化建议）
```

### 模板 C：仅注入日志（Phase 1-2）

```
请帮我在新的训练工程中注入 DEBUG 日志：

## 工程信息
- 训练框架: mmengine
- 代码路径: /home/user/new_project/
- 训练循环文件: custom_engine/train_loop.py
- Dataset 文件: datasets/my_dataset.py
- Model Wrapper: models/wrapper.py

## 机型信息
- 机型: 752T (昇腾 NPU)
- Worker 文件: custom_npu/worker.py

## 日志要求
- 日志级别: L2（默认，含 Dataset/Compose 业务层日志）
- 覆盖训练循环、DataLoader、Worker、Dataset 四个层级
- 只需要通用日志，不需要业务特定的（如 ld_data_pipeline）
```

### 模板 D：优化迭代（Phase 5）

```
基于上次分析报告，请选择优化方案并执行迭代验证：

## 选择优化方案
- 选择: 优化 filter_process（报告建议方案 1）

## SSH 连接信息
- 地址: user@10.x.x.x
- 端口: 22
- 认证: 密码 xxxxxx

## 训练信息
- 代码路径: /home/user/model_factory/
- 启动命令: bash tools/dist_train.sh configs/task/model/model.py 8
- 日志输出路径: /home/user/model_factory/workdir/output_v2/
- 训练步数: 300
```

---

## 九、Skill 核心参数清单

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `debug_log_level` | `L2` | **日志分级**: `L1`=仅框架层（monkey-patch），`L2`=框架层+业务层（默认，含 Dataset/Compose） |
| `framework` | `mmengine` | 训练框架 |
| `hardware` | `560T` | 训练机型（560T/752T/910B/A100/H100） |
| `train_steps` | `300` | 训练步数 |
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
| `ssh_port` | `22` | SSH 端口 |
| `log_level` | `INFO` | 日志级别 |

---

## 十、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 训练循环日志模板 | `templates/train_loop_debug.py` | ✅ 已有 | Phase 2 注入训练循环日志时 |
| train_step 日志模板 | `templates/train_step_debug.py` | ✅ 已有 | Phase 2 注入 train_step 日志时 |
| Worker/Fetcher 日志模板 | `templates/fetch_worker_debug.py` | ✅ 已有 | Phase 2 注入 Worker 层日志时 |
| Dataset 日志模板 | `templates/dataset_debug.py` | ✅ 已有 | Phase 2 注入业务层日志时 |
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
