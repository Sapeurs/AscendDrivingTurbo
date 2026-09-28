---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# ============================================================
name: training-perf-tuning
description: |
  智驾大模型训练性能调优 — 总控 Skill。
  整合 7 个原子 Skill（训练DEBUG日志框架、CPU绑核、step数据对比、显存优化、通信优化、低效代码优化、数据预处理优化），
  提供从环境探测到 iterative 优化的端到端解决方案。
  支持单项优化，也支持按推荐顺序组合执行全流程调优。
  当用户提出"训练调优"、"性能优化全流程"、"训练性能调优"、"端到端优化"、
  "training-perf-tuning"时，使用当前 skill。
version: 1.0.0
keywords:
  - 训练调优
  - 性能优化全流程
  - 端到端优化
  - 智驾大模型
  - NPU 训练优化
  - 昇腾调优
  - training-perf-tuning
  - 全流程调优
  - 组合优化
triggers:
  - 训练调优
  - 性能优化全流程
  - 端到端优化
  - 全流程调优
  - 组合优化
  - 智驾大模型训练优化
  - training-perf-tuning
metadata:
  author: user
  category: orchestration
  atomic_skills:
    - skill-01  # CPU绑核
    - skill-02  # 数据预处理优化
    - skill-03  # 显存优化
    - skill-04  # 通信优化
    - skill-05  # 低效代码优化
    - skill-06  # 训练DEBUG日志框架
    - skill-07  # step数据对比工具
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---
# 智驾大模型训练性能调优 — 总控 Skill

> **端到端解决方案**：整合 7 个原子 Skill，覆盖从环境探测、绑核配置、显存通信调优、
> 代码反模式扫描、数据预处理异步化到迭代验证的完整链路。支持单项执行，也支持按推荐顺序组合使用。

---

## 多 Agent 兼容

本 Skill 支持多种 AI 编码 Agent 导入使用。通过 `workdir/skill/convert_skills.py` 自动生成适配格式：


| Agent                  | 格式        | 路径                             | 状态      |
| ---------------------- | ----------- | -------------------------------- | --------- |
| Claude Code / OpenCode | SKILL.md    | `.claude/skills/<name>/SKILL.md` | ✅ 原生   |
| Cursor                 | .mdc        | `.cursor/rules/<name>.mdc`       | ✅ 已适配 |
| OpenAI Codex           | AGENTS.md   | `AGENTS.md`                      | ✅ 已适配 |
| Cline / Roo Code       | .clinerules | `.clinerules/<name>.md`          | ✅ 已适配 |

> **重新生成**: `python workdir/skill/convert_skills.py`
> **清除生成**: `python workdir/skill/convert_skills.py --clean`

---

## 一、定位与架构

### 1.1 总控定位

本 Skill 是 **编排层**，不直接执行具体优化操作，而是：

```
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              总控 Skill「训练性能调优」                                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐   │
│  │ Skill 01 │ │ Skill 02 │ │ Skill 03 │ │ Skill 04 │ │ Skill 05 │ │ Skill 06 │ │ Skill 07 │   │
│  │ CPU绑核  │ │ 数据预处理│ │ 显存优化 │ │ 通信优化 │ │ 低效代码 │ │ DEBUG日志│ │ step对比 │   │
│  │          │ │          │ │          │ │          │ │          │ │          │ │          │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘   │
│  绑核配置    异步H2D     DDP桶/显存  HCCL调优    代码扫描    DEBUG日志   数据对比          │
│  多方案对比   预取重叠    碎片管理    通信缓冲    训练验证    性能分析    Excel报表         │
│  效果评估    NoneDP      参数联动    多机线性    迭代修复    迭代优化    趋势图表          │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 原子 Skill 概览


| #  | Skill 名称        | 目录                    | 核心能力                                                        | 功能描述                                                                                               | 适用场景                        |
| -- | ----------------- | ----------------------- | --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------- |
| 01 | CPU绑核           | `01-cpu-core-binding/`           | 环境探测 → 绑核配置 → 训练验证 → 效果评估 → 迭代优化        | 环境基础。绑核是所有后续优化的前提，收益大，成本低（仅配置环境变量+脚本）                              | NPU 训练 CPU 资源争抢、线性度差 |
| 02 | 数据预处理优化    | `02-data-preprocessing-optimization/`    | NoneDataPreprocessor + async_prefetch → H2D 与训练计算重叠     | 异步化改造。将数据预处理（H2D 传输）放到异步线程+独立 Stream，与训练计算重叠，消除数据搬运瓶颈         | 数据搬运瓶颈、H2D 延迟高        |
| 03 | 显存优化          | `03-memory-optimization/`          | DDP bucket_cap_mb + static_graph + 显存管理参数调优 → 效果对比 | 参数调优。在绑核基础上调整 DDP bucket/显存参数，收益显著（显存碎片减少，梯度同步效率提升），无代码改动 | 显存碎片化、DDP 梯度同步效率低  |
| 04 | 通信优化          | `04-communication-optimization/`          | HCCL 通信参数调优（HCCL_BUFFSIZE、HCCL_ALGO 等）→ 效果对比     | 通信调优。调整 HCCL 参数优化多机通信效率，收益显著（多机线性度再提升 5-10pp），无代码改动              | 多机通信瓶颈、跨机延迟高        |
| 05 | 低效代码优化      | `05-inefficient-code-optimization/`      | 44 个案例扫描 → 优化方案 → SSH 远程训练验证 → 迭代对比       | 代码扫描。先用 44 个案例的排查清单扫描代码，生成问题清单和优先级排序，**不改代码**                     | 代码级性能反模式排查与修复      |
| 06 | 训练DEBUG日志框架 | `06-training-debug-log-framework/` | 注入 DEBUG 日志 → 远程训练 → 性能瓶颈分析 → 代码优化迭代     | 精确定位。对 Stage 5 发现的热点区域注入 DEBUG 日志，获取函数级/算子级耗时数据，确认优化方向            | 需要精确定位性能瓶颈时          |
| 07 | step数据对比工具  | `07-step-data-comparison-tool/`  | 解析训练日志 → 提取 step 级耗时 → 生成 Excel 对比报表         | 量化对比优化前后效果                                                                                   | 量化对比优化前后效果            |

### 1.3 使用方式

```
方式 A：单项优化
  → 用户直接触发某个原子 Skill（如"帮我做 CPU 绑核优化"）
  → 总控 Skill 不介入，由原子 Skill 独立完成

方式 B：组合优化（推荐）
  → 用户触发总控 Skill（如"帮我做全流程训练调优"）
  → 总控 Skill 按推荐顺序编排各原子 Skill 的执行
  → 每个阶段输出量化结果，作为下一阶段的基线

方式 C：自定义组合
  → 用户选择需要执行的原子 Skill 子集
  → 总控 Skill 按用户指定顺序编排
```

---

## 二、推荐优化顺序

### 2.1 为什么是这个顺序

```
                     收益大 ←──────────────────────→ 收益小
                     成本低 ←──────────────────────→ 成本高
                     基础层 ←──────────────────────→ 精细层

Stage 1     Stage 2        Stage 3         Stage 4        Stage 5         Stage 6         Stage 7
CPU绑核  →  数据预处理  →  显存优化      →  通信优化      →  低效代码排查  →  DEBUG日志   →  低效代码优化
\(Skill 01\)  \(Skill 02\)     \(Skill 03\)      \(Skill 04\)      \(Skill 05\)      \(Skill 06\)     \(Skill 05\)
                                                                     
环境基础     异步H2D       DDP桶/显存    HCCL调优        代码扫描        精确定位       代码修复
             预取重叠      碎片管理      通信缓冲        不改代码                      \+ 训练验证
```


| 阶段        | Skill                     | 理由                                                                                                       |
| ----------- | ------------------------- | ---------------------------------------------------------------------------------------------------------- |
| **Stage 1** | Skill 01-cpu-core-binding          | 环境基础。绑核是所有后续优化的前提，收益大（8机线性度可从 57% 提升到 80%+），成本低（仅配置环境变量+脚本） |
| **Stage 2** | Skill 02-data-preprocessing-optimization   | 异步化改造。将数据预处理（H2D 传输）放到异步线程+独立 Stream，与训练计算重叠，消除数据搬运瓶颈             |
| **Stage 3** | Skill 03-memory-optimization         | 参数调优。在绑核基础上调整 DDP bucket/显存参数，收益显著（显存碎片减少，梯度同步效率提升），无代码改动     |
| **Stage 4** | Skill 04-communication-optimization         | 通信调优。调整 HCCL 参数优化多机通信效率，收益显著（多机线性度再提升 5-10pp），无代码改动                  |
| **Stage 5** | Skill 05 低效代码**排查** | 代码扫描。先用 44 个案例的排查清单扫描代码，生成问题清单和优先级排序，**不改代码**                         |
| **Stage 6** | Skill 06 DEBUG日志        | 精确定位。对 Stage 5 发现的热点区域注入 DEBUG 日志，获取函数级/算子级耗时数据，确认优化方向                |
| **Stage 7** | Skill 05 低效代码**优化** | 代码修复 + 训练验证。按 Stage 5 的优先级逐个修复，通过 SSH 远程训练验证收益，迭代选出最优方案              |

### 2.2 预期累计收益


| 阶段      | 优化项           | 单机预期收益 | 8机预期收益 | 累计（8机）                |
| --------- | ---------------- | ------------ | ----------- | -------------------------- |
| 基线      | —               | 9.30s        | 16.24s      | —                         |
| Stage 1   | CPU绑核          | ~40%         | ~65% 线性度 | 线性度 57% → 80%+         |
| Stage 2   | 数据预处理异步化 | ~5-15%       | ~5-15%      | step 再降 5-15%            |
| Stage 3   | 显存优化         | ~5%          | ~6%         | 显存碎片减少，梯度同步提升 |
| Stage 4   | 通信优化         | ~3%          | ~4%         | 线性度 80% → 85%+         |
| Stage 5+7 | 低效代码         | ~8%          | ~8%         | step 再降 8%+              |
| **合计**  | **全流程**       | **~55%**     | **~60%**    | **16.24s → ~6.5s**        |

> 以上为 OneModel 感知模型在昇腾 910B 上的实测参考值，实际收益因模型而异。

---

## 三、会话缓存机制

### 3.1 设计目标

在全流程调优中，SSH 连接信息、远程代码路径等参数被多个原子 Skill 反复使用。
**会话缓存机制**让用户只需输入一次，后续所有 Stage 自动复用，避免重复询问。

```
用户首次输入                    后续所有 Stage
  SSH: 10.0.0.100       ──→   Skill 02 自动读取
  Port: 30693              ──→   Skill 01 自动读取
  PEM:  /path/to/key.pem   ──→   Skill 02 自动读取
  Code: /home/train-user/xxx  ──→   Skill 03 自动读取
  Train: bash tools/...    ──→   Skill 04 自动读取
         ↓                      全部自动读取
    写入 .tuning_session.json
```

### 4.2 缓存文件

缓存存储在 `workdir/.tuning_session.json`：

```json
{
  "session_id": "tuning_20260909_143022",
  "created_at": "2026-09-09T14:30:22",
  "updated_at": "2026-09-09T15:45:10",

  "ssh": {
    "host": "10.0.0.100",
    "port": 30693,
    "user": "train-user",
    "key_file": "/path/to/keypair-train.pem"
  },

  "remote": {
    "code_path": "/home/train-user/model_factory/",
    "log_path": "/home/train-user/logs/",
    "python_env": "PyTorch-2.7.1"
  },

  "training": {
    "train_cmd": "bash tools/dist_train.sh configs/one_model.py 8",
    "machine_count": 8,
    "npus_per_machine": 8,
    "target_steps": 300,
    "stat_range": "11~300",
    "model_type": "OneModel"
  },

  "stages_completed": [1, 2],
  "current_stage": 3,

  "baselines": {
    "stage0_step_time": null,
    "stage1_step_time": 9.25,
    "stage2_step_time": 8.69
  }
}
```

### 4.3 缓存读写规则


| 规则              | 说明                                                        |
| ----------------- | ----------------------------------------------------------- |
| **首次收集**      | Phase 0 向用户收集全部参数，写入缓存文件                    |
| **自动复用**      | 后续 Stage 启动时，先读缓存，有值则跳过询问                 |
| **增量更新**      | 每个 Stage 完成后，更新`stages_completed` 和 `baselines`    |
| **手动覆盖**      | 用户可随时说"修改 SSH 地址"，Agent 更新缓存                 |
| **跨 Skill 传递** | 总控将缓存参数作为上下文传给原子 Skill，原子 Skill 无需再问 |
| **会话过期**      | 超过 7 天的缓存，提示用户确认是否继续使用                   |
| **新会话**        | 用户说"新建调优会话"时，清空缓存重新收集                    |

### 4.4 Agent 执行逻辑

```python
# Phase 0 环境准备 — 伪代码

session = load_session("workdir/.tuning_session.json")

if session and session.is_fresh():
    # 缓存有效，展示给用户确认
    print(f"检测到上次调优会话:")
    print(f"  SSH:  {session.ssh.user}@{session.ssh.host}:{session.ssh.port}")
    print(f"  代码: {session.remote.code_path}")
    print(f"  训练: {session.training.train_cmd}")
    print(f"  已完成: Stage {session.stages_completed}")
    print()
    ask("是否继续使用此会话？(Y/修改/新建)")
else:
    # 无缓存或已过期，收集参数
    session = collect_from_user()
    session.save()

# 后续 Stage 直接使用 session 中的参数
```

### 4.5 传递给原子 Skill 的方式

总控 Skill 在调用原子 Skill 时，将缓存参数注入上下文：

```
总控 → Skill 02:
  "SSH: train-user@10.0.0.100:30693 (pem: /path/to/keypair-train.pem)
   代码路径: /home/train-user/model_factory/
   训练命令: bash tools/dist_train.sh configs/one_model.py 8
   训练步数: 300
   统计区间: step 11~300
   请执行 CPU 绑核优化。"

总控 → Skill 01:
  "SSH/代码/训练命令: [同上，从缓存读取]
   当前基线 step 耗时: 9.25s (Stage 1 绑核后)
   请执行 CPU 绑核优化。"

总控 → Skill 02:
  "SSH/代码/训练命令: [同上，从缓存读取]
   当前基线 step 耗时: 8.69s (Stage 2 显存优化后)
   请执行数据预处理优化。"
```

原子 Skill 收到这些参数后，**不再向用户重复询问**，直接进入执行阶段。

### 4.6 用户快捷命令


| 用户输入          | Agent 行为                                   |
| ----------------- | -------------------------------------------- |
| "查看当前会话"    | 展示缓存文件中的全部参数                     |
| "修改 SSH 地址"   | 更新`ssh.host` 字段                          |
| "修改代码路径"    | 更新`remote.code_path` 字段                  |
| "新建调优会话"    | 清空缓存，重新收集参数                       |
| "从 Stage 3 开始" | 跳过 Stage 1-2，直接使用缓存参数进入 Stage 3 |
| "清除基线数据"    | 重置`baselines`，保留其他参数                |

---

## 四、通用工作流

### 4.1 工作流总览

```
Step 0: 信息收集 + 框架验证
         ↓
    [Agent 生成初步分析报告]
         ↓
    [用户选择执行模式]
         ↓
    [用户选择输出类型（可多选）]
         ↓
  ┌──────┼──────────┬──────────────┬──────────────┐
  ↓      ↓          ↓              ↓              ↓
输出1   输出2       输出3          输出4          输出5
初步    代码修改    迭代训练验证   性能统计对比   最终报告
分析报告
```

> **核心理念**：用户不需要走完全部流程。每种输出都是独立可选的，用户可以只选一种，也可以多选组合。

---

### 4.2 Step 0：信息收集与框架验证

#### 4.2.1 代码提供方式（三选一）


| 方式                 | 说明                                           | 适用场景            |
| -------------------- | ---------------------------------------------- | ------------------- |
| **A. SSH 远程代码**  | Agent 通过 SSH 连接远程 NPU 环境，直接读取代码 | 有 NPU 环境访问权限 |
| **B. 本地代码路径**  | 用户提供本地代码路径，Agent 直接读取扫描       | 代码已在本地        |
| **C. 粘贴/上传代码** | 用户直接粘贴关键代码片段或上传文件             | 只需分析少量文件    |

> 优先从会话缓存读取（如有缓存）。无缓存时向用户收集。

#### 4.2.2 框架检测（Agent 自动执行）

Agent 读取代码后，自动检测以下项：


| 检测项        | 检测方法                                        | 说明             |
| ------------- | ----------------------------------------------- | ---------------- |
| mmengine 框架 | 检查`import mmengine` / `mmengine.Runner`       | 核心框架匹配     |
| MMDetection3D | 检查`import mmdet3d` / 3D 检测模型配置          | 子框架匹配       |
| Config 结构   | 检查`configs/` 目录、`train_cfg` / `test_cfg`   | 配置规范         |
| DataLoader    | 检查`DataLoader` 类型、`workers_per_gpu` 配置   | 数据加载瓶颈评估 |
| NPU 适配      | 检查`torch_npu` / `npu.dist` / HCCL 配置        | 运行环境匹配     |
| 分布式训练    | 检查`dist_train.sh` / `DistributedDataParallel` | 多机训练评估     |

#### 4.2.3 框架验证结果

Agent 向用户展示检测结果：

```
框架检测报告:
┌───────────────────────────────────┐
│ ✅ mmengine 框架 — 匹配           │
│ ✅ MMDetection3D — 匹配           │
│ ✅ NPU 适配 (torch_npu) — 匹配    │
│ ✅ 分布式训练 (DDP/HCCL) — 匹配   │
│ ⚠️ DataLoader workers=8 — 建议优化 │
└───────────────────────────────────┘
结论: 代码适用本 Skill 体系，可以继续优化。
```

如果框架不匹配：

```
框架检测报告:
┌───────────────────────────────────┐
│ ❌ 未检测到 mmengine 框架          │
│ ℹ️ 检测到: PyTorch 原生训练代码     │
└───────────────────────────────────┘
结论: 部分 Skill 仍可适用（如低效代码扫描、数据预处理优化），
但绑核/通信优化的具体方案需要根据代码结构调整。
```

---

### 4.3 执行模式选择

Agent 根据用户环境和需求，推荐执行模式：


| 模式                  | 说明                                                          | 适用条件                  | Agent 行为                                               |
| --------------------- | ------------------------------------------------------------- | ------------------------- | -------------------------------------------------------- |
| **A. Agent 自主执行** | Agent 通过 SSH 连接 NPU 环境，自主完成训练和日志收集          | SSH + NPU 环境可访问      | 全自动：修改代码 → 远程训练 → 收集日志 → 分析         |
| **B. 用户协助执行**   | Agent 指导修改代码，用户自行执行训练，将日志提供给 Agent 分析 | 无 SSH 或用户希望手动控制 | 半自动：修改代码 → 指导用户训练 → 用户提供日志 → 分析 |
| **C. 混合模式**       | Agent 远程执行部分操作，用户执行部分操作                      | 部分环境可远程访问        | 灵活组合                                                 |

**Agent 判断逻辑**：

```python
if user_provides_ssh:
    if user_says_manual:
        mode = "C"  # 混合
    else:
        mode = "A"  # Agent 自主
else:
    mode = "B"  # 用户协助
```

---

### 4.4 用户选择输出类型（可多选）

Step 0 完成后，Agent 展示初步分析并请用户选择需要的输出：


| 输出       | 名称                 | 说明                                               | 是否需要训练    | 对应原子 Skill    |
| ---------- | -------------------- | -------------------------------------------------- | --------------- | ----------------- |
| **输出 1** | 初步分析报告         | 框架匹配、适用性评估、优化方案列表、各方案预计收益 | 否              | Skill 05 扫描     |
| **输出 2** | 代码修改             | 实际修改代码（绑核配置/数据预处理/低效代码修复等） | 否              | Skill 02/04/05/06 |
| **输出 3** | 迭代训练验证         | 修改代码 → 训练 → 收集日志（Agent 或用户执行）   | 是              | 全部 Skill        |
| **输出 4** | 性能统计与方案对比   | 解析训练日志，生成 step 级统计、对比 Excel、趋势图 | 需要日志        | Skill 03          |
| **输出 5** | 最终优化方案结论报告 | 汇总所有优化方案，输出完整验证对比和最终推荐       | 需要 1-4 的结果 | 总控 Skill        |

**用户选择示例**：

```
Agent: 框架检测完成，您的代码适用本 Skill 体系。
       以下是您可以选择的输出类型：
       1. 初步分析报告 — 评估优化空间和预计收益
       2. 代码修改 — 实际修改代码
       3. 迭代训练验证 — 训练并收集结果
       4. 性能统计对比 — 对比不同方案的训练日志
       5. 最终优化报告 — 汇总所有优化结论

       请选择您需要的输出（可多选，如 "1+2+5"）：

用户: 我选 1+2+5
Agent: 好的，将依次执行：输出1（初步分析）→ 输出2（代码修改）→ 输出5（最终报告）
```

**默认行为**：

- 用户说"帮我做全流程训练调优" → 默认选择全部 5 个输出
- 用户说"帮我做绑核优化" → 推荐选择 1+2+3+4（分析→修改→验证→对比）
- 用户说"帮我分析下代码" → 仅选择输出 1

---

### 4.5 输出 1：初步分析报告

**目标**：评估代码适用性，列出优化方案和预计收益，让用户决定是否继续。

**执行内容**：

1. 基于 Step 0 的框架检测结果
2. 调用 Skill 05 的 Phase 2（代码扫描）— 基于 44 个案例的排查清单扫描
3. 评估各优化维度的适用性和预计收益：


| 优化维度         | 适用性                              | 预计收益            | 优先级 |
| ---------------- | ----------------------------------- | ------------------- | ------ |
| CPU 绑核         | ✅ 适用 / ⚠️ 部分适用 / ❌ 不适用 | 8机线性度 57%→80%+ | P0     |
| 显存优化         | ✅ / ⚠️ / ❌                      | step 再降 5-6%      | P1     |
| 通信优化         | ✅ / ⚠️ / ❌                      | step 再降 3-4%      | P1     |
| 低效代码         | ✅ / ⚠️ / ❌                      | step 再降 5-8%      | P1     |
| 数据预处理异步化 | ✅ / ⚠️ / ❌                      | step 再降 5-15%     | P2     |

4. 生成初步分析报告

**输出产物**：

- 框架匹配报告
- 各优化维度适用性评估
- 优化方案列表（含优先级和预计收益）
- 建议的执行顺序

**输出路径**：`workdir/reports/初步分析报告.md`

---

### 4.6 输出 2：代码修改

**目标**：根据用户选择的优化方案，实际修改代码。

**前置条件**：

- 如果用户同时选择了输出 1：基于初步分析报告的推荐方案
- 如果用户未选择输出 1：Agent 先做快速评估，再推荐方案

**执行内容**（按优化维度分别执行）：

#### 4.6.1 CPU 绑核配置（Skill 01）

1. 检测 CPU 拓扑、NUMA 节点
2. 生成绑核配置（NPU/DataLoader/Python 4 段分配）
3. 修改启动脚本或生成环境变量配置

**代码修改**：

- 绑核脚本（如 `tools/dist_train.sh` 中添加 `ASCEND_RT_VISIBLE_DEVICES`、`BIND_CORE_FLAG` 等）
- DataLoader worker 亲和性配置

#### 4.6.2 数据预处理优化（Skill 02）

1. 检测 static_graph 可行性
2. 生成 DDP bucket 参数配置
3. 生成显存管理参数配置

**代码修改**：

- DDP 参数：`bucket_cap_mb`、`static_graph`
- 显存参数：`PYTORCH_NPU_ALLOC_CONF` 等

#### 4.6.3 显存优化（Skill 03）

1. 检测当前 HCCL 配置
2. 生成 HCCL 通信参数配置

**代码修改**：

- 环境变量：`HCCL_ALGO`、`HCCL_BUFFSIZE`、`HCCL_INTRA_PCIE_ENABLE` 等

#### 4.6.4 通信优化（Skill 04）

1. 基于排查报告的 Top N 优先级，逐个修复
2. 常见修复：
   - `.item()` 批量替代 → 向量化操作
   - `torch.inverse()` NPU 替代路径
   - D2H 同步消除（`.item()` → 批量对比）
   - 小算子合并

#### 4.6.5 低效代码修复（Skill 05）

1. 注册 `NoneDataPreprocessor`（空操作预处理器）
2. 在配置文件中启用 `data_preprocessor=dict(type="NoneDataPreprocessor")`
3. 在训练 Loop 中实现 `async_prefetch`：
   - 初始化 `ThreadPoolExecutor(max_workers=2)`
   - 创建 `BaseDataPreprocessor` 在 NPU 上
   - 创建独立 `torch.npu.Stream()`
   - 实现异步数据加载 + 预处理 + H2D + 元数据搬运
4. 在 `forward_train` 中适配 NPU 元数据处理

**执行模式差异**：

- **模式 A（Agent 自主）**：Agent 通过 SSH 直接修改远程代码
- **模式 B（用户协助）**：Agent 输出修改方案（diff 格式），用户手动应用
- **模式 C（混合）**：Agent 修改部分，用户修改部分

**输出产物**：

- 修改后的代码文件（或 diff 补丁）
- 每个修改点的说明文档

---

### 4.7 输出 3：迭代训练验证

**目标**：对修改后的代码执行训练，收集日志，验证优化效果。

**前置条件**：

- 需要训练环境（NPU/GPU）
- 如果用户已选择输出 2：使用修改后的代码
- 如果用户未选择输出 2：用户自行修改代码后提供给 Agent

**执行内容**：

1. 启动训练（Agent 或用户执行）
2. 训练指定步数（默认 300 步）
3. 收集训练日志
4. 可选：多方案对比（基线 vs 方案 A vs 方案 B ...）

**执行模式差异**：


| 模式              | Agent 行为                                   | 用户行为                     |
| ----------------- | -------------------------------------------- | ---------------------------- |
| **A. Agent 自主** | SSH 远程启动训练 → 监控进度 → 自动收集日志 | 等待结果                     |
| **B. 用户协助**   | 提供训练命令和注意事项 → 等待用户提供日志   | 执行训练 → 复制日志给 Agent |
| **C. 混合**       | Agent 远程启动部分训练，用户执行部分         | 配合执行                     |

**Agent 自主执行时的训练监控**：

- 实时监控训练进度（step 数、loss、速度）
- 异常检测：loss 爆炸、OOM、训练卡住
- 达到目标步数后自动终止并收集日志

**输出产物**：

- 训练日志文件（`workdir/logs/train_方案N.log`）
- 训练状态报告（步数、耗时、异常记录）

---

### 4.8 输出 4：性能统计与方案对比

**目标**：解析训练日志，生成 step 级性能统计，对比不同优化方案。

**前置条件**：

- 需要至少一份训练日志（来自输出 3 或用户提供）
- 如果有基线日志 + 优化后日志，可做对比

**执行内容**：

1. 调用 Skill 07（`parse_training_log.py`）解析日志
2. 提取每步 `time` / `data_time` / `memory`
3. 统计 step 11~300 区间均值（跳过前 10 步 warmup）
4. 如果有多份日志，生成对比 Excel：
   - 各方案的 step 耗时均值
   - 对比曲线（趋势图）
   - spike 检测（异常波动点）
   - 收益百分比

**日志获取方式**：

- Agent 从 SSH 远程获取（模式 A）
- 用户提供日志文件路径或粘贴日志内容（模式 B）

**输出产物**：

- 性能统计 Excel（`workdir/reports/compare_方案N.xlsx`）
- 各方案 step 耗时统计表
- 趋势图和对比曲线

---

### 4.9 输出 5：最终优化方案结论报告

**目标**：汇总所有已完成的优化，输出完整的验证对比和最终推荐。

**前置条件**：

- 至少需要输出 1 的结果（初步分析）
- 如有输出 3+4 的结果，报告更完整

**报告内容**：

```markdown
# 智驾大模型训练性能调优 — 最终优化报告

## 概要
- 模型: [模型名称]
- 平台: 昇腾 910B × [N] 卡 × [M] 机
- 框架: mmengine / MMDetection3D
- 调优周期: [开始日期] ~ [结束日期]

## 优化方案汇总

| # | 优化项 | 类型 | step 耗时 | 收益 | 验证状态 |
|---|--------|------|----------|------|---------|
| 1 | CPU 绑核 | 配置 | [X₁]s | ↓[R₁]% | ✅ 已验证 / 📋 预估 |
| 2 | 通信参数调优 | 配置 | [X₂]s | ↓[R₂]% | ✅ / 📋 |
| 3 | 低效代码修复 | 代码 | [X₃]s | ↓[R₃]% | ✅ / 📋 |
| 4 | 数据预处理异步化 | 代码 | [X₄]s | ↓[R₄]% | ✅ / 📋 |
| **合计** | **全流程** | — | **[Xf]s** | **↓[Rf]%** | — |

## 最优方案推荐
- 推荐方案: [描述]
- 综合收益: [数值]
- 实施成本: [评估]

## 最终配置
### 环境变量
### 代码修改清单
### 数据预处理异步化配置

## 后续建议
```

**输出路径**：`workdir/reports/训练性能调优最终报告.md`

---

## 五、用户确认节点

> **⚠️ 每个关键决策点，必须展示结果并请用户确认后再继续。**

### 5.1 确认流程


| 确认点        | 展示内容                    | 用户决策                       |
| ------------- | --------------------------- | ------------------------------ |
| Step 0 后     | 框架检测报告 + 执行模式推荐 | 确认框架/调整参数/选择执行模式 |
| 选择输出类型  | 5 种输出说明 + Agent 推荐   | 选择需要的输出（可多选）       |
| 输出 1 完成后 | 初步分析报告                | 确认方案/调整/追加输出         |
| 输出 2 完成后 | 代码修改清单                | 确认修改/调整方案              |
| 输出 3 完成后 | 训练日志 + 状态报告         | 确认训练结果/重做              |
| 输出 4 完成后 | 性能统计 Excel + 对比图     | 确认数据/补充日志              |
| 输出 5 完成后 | 最终优化报告                | 完成/新一轮优化                |

### 5.2 用户可选操作

- ✅ 确认，继续下一项
- 🔧 调整当前项的参数/方案
- ➕ 追加选择其他输出类型
- ⏭️ 跳过当前项
- 🔄 重做当前项
- ❌ 终止

---

## 六、单项优化模式

当用户只需要执行某个原子 Skill 时，总控 Skill 直接调度对应的原子 Skill：


| 用户请求                 | 触发的原子 Skill            | 执行内容                              |
| ------------------------ | --------------------------- | ------------------------------------- |
| "帮我做 CPU 绑核"        | Skill 01                    | 独立执行绑核全流程                    |
| "帮我做数据预处理优化"   | Skill 02                    | 排查 + 修改 + 训练验证                |
| "帮我加异步预取"         | Skill 02                    | NoneDataPreprocessor + async_prefetch |
| "排查数据搬运瓶颈"       | Skill 02 Phase 1-2          | 仅排查，生成分析报告                  |
| "帮我优化显存配置"       | Skill 03                    | 独立执行显存优化                      |
| "帮我优化通信配置"       | Skill 04                    | 独立执行通信优化                      |
| "帮我扫描低效代码"       | Skill 05 Phase 2            | 仅扫描，不训练                        |
| "帮我验证这个优化的效果" | Skill 05 Phase 4 + Skill 07 | 远程训练 + 对比                       |
| "帮我加 DEBUG 日志"      | Skill 06                    | 注入日志 + 分析                       |
| "帮我对比两份训练日志"   | Skill 07                    | 生成 Excel 对比报表                   |

---

## 七、导入导出

### 6.1 一键导出（打包全部 Skill）

使用 `scripts/export_skills.py` 将全部 Skill 打包为 zip：

```bash
python skill/00-training-perf-orchestration/scripts/export_skills.py \
  --output ./training_perf_tuning_skills.zip
```

打包内容：

```
training_perf_tuning_skills/
├── 00-training-perf-orchestration/
│   └── SKILL.md
├── 01-cpu-core-binding/
│   ├── SKILL.md
│   ├── reference/
│   └── templates/
├── 02-data-preprocessing-optimization/
│   ├── SKILL.md
│   └── reference/
├── 03-memory-optimization/
│   ├── SKILL.md
│   ├── reference/
│   └── templates/
├── 04-communication-optimization/
│   ├── SKILL.md
│   ├── reference/
│   └── templates/
├── 05-inefficient-code-optimization/
│   ├── SKILL.md
│   └── reference/
├── 06-training-debug-log-framework/
│   ├── SKILL.md
│   ├── references/
│   └── templates/
└── 07-step-data-comparison-tool/
    └── log_analysis_skill/
        ├── SKILL.md
        ├── README.md
        ├── scripts/
        └── test/
```

### 6.2 一键导入

```bash
# 解压到目标项目的 skill 目录
python scripts/import_skills.py \
  --zip ./training_perf_tuning_skills.zip \
  --target /path/to/project/skill/
```

### 6.3 单独使用某个原子 Skill

每个原子 Skill 都可以独立使用，只需拷贝对应目录：

```bash
# 只需要 CPU 绑核
cp -r skill/01\ CPU绑核/ /target/skill/

# 只需要日志对比工具
cp -r skill/07\ step数据对比工具/log_analysis_skill/ /anywhere/
```

---

## 八、Skill 依赖关系

```
                    ┌─────────────┐
                    │  总控 Skill  │
                    │  (编排层)    │
                    └──────┬──────┘
                           │ 调度
          ┌────────────────┼────────────────┐
          │                │                │
    ┌─────▼─────┐   ┌─────▼─────┐   ┌─────▼─────┐
    │ Skill 01  │   │ Skill 02  │   │ Skill 03  │
    │ CPU绑核   │   │ 数据预处理│   │ 显存优化  │
    └─────┬─────┘   └─────┬─────┘   └─────┬─────┘
          │                │                │
          │         ┌──────┴──────┐         │
          │         │             │         │
          │   ┌─────▼─────┐  ┌───▼────┐    │
          │   │ Skill 07  │  │Skill 04│    │
          │   │ step对比  │  │通信优化│    │
          │   └───────────┘  └───┬────┘    │
          │                      │         │
    ┌─────▼─────┐         ┌─────▼─────┐   │
    │ Skill 06  │         │ Skill 05  │   │
    │ DEBUG日志 │         │ 低效代码  │   │
    └───────────┘         └───────────┘   │
                                          │
                                 │         │
          └──────────────────────┼─────────┘
                                 │
                          Skill 07 被 Skill 01/02/03/04/05/06
                          在效果评估阶段调用
```

**核心依赖**：

- Skill 01 建议作为 **第一步**，是所有后续优化的环境基础
- Skill 02 是 **数据流优化**，建议在绑核（Skill 01）后立即实施
- Skill 03-memory-optimization 和 Skill04-communication-optimization 可独立执行，也可组合使用
- Skill 05-inefficient-code-optimization为 **独立扫描工具**，不依赖其他 Skill，可随时执行
- Skill 06 是 **诊断基础**，Skill 01/02/03/04/05 可选前置使用
- Skill 07 是 **基础工具**，被其他 6 个 Skill 在"效果评估"阶段调用

---

## 九、输出产物

### 9.1 按输出类型分类


| 输出       | 产物                 | 路径                                       |
| ---------- | -------------------- | ------------------------------------------ |
| **输出 1** | 框架匹配报告         | `workdir/reports/框架检测报告.md`          |
| **输出 1** | 初步分析报告         | `workdir/reports/初步分析报告.md`          |
| **输出 2** | 绑核配置/脚本        | `workdir/configs/bind_core_config.sh`      |
| **输出 2** | 通信显存参数配置     | `workdir/configs/comm_mem_config.sh`       |
| **输出 2** | 代码修改 diff        | `workdir/reports/代码修改清单.md`          |
| **输出 2** | 数据预处理异步化配置 | `workdir/configs/async_prefetch_config.md` |
| **输出 3** | 训练日志             | `workdir/logs/train_方案N.log`             |
| **输出 3** | 训练状态报告         | `workdir/reports/train_status.md`          |
| **输出 4** | 绑核对比 Excel       | `workdir/reports/bind_core_compare.xlsx`   |
| **输出 4** | 通信显存对比 Excel   | `workdir/reports/comm_mem_compare.xlsx`    |
| **输出 4** | 各方案对比 Excel     | `workdir/reports/compare_方案N.xlsx`       |
| **输出 4** | 低效代码排查报告     | `workdir/reports/低效代码排查报告.md`      |
| **输出 5** | 最终优化报告         | `workdir/reports/训练性能调优最终报告.md`  |
| **全局**   | 会话缓存             | `workdir/.tuning_session.json`             |
| **全局**   | 最终配置脚本         | `workdir/configs/final_env_config.sh`      |

---

## 十、示例交互

### 示例 1：全流程调优（全部 5 个输出）

```
用户: 帮我做全流程训练性能调优

Agent:
1. [Step 0] 信息收集
   → 检查会话缓存... 无缓存
   → 向用户收集:
     SSH: train-user@10.0.0.100:30693 (pem: keypair-train.pem)
     代码: /home/train-user/model_factory/
     训练: bash tools/dist_train.sh configs/one_model.py 8
     机器: 8
   → 自动框架检测:
     ✅ mmengine ✅ MMDetection3D ✅ torch_npu ✅ DDP/HCCL
   → 执行模式: A（Agent 自主执行）

2. [选择输出] Agent 推荐:
   "您的代码适用本 Skill 体系。建议执行全部 5 个输出。"
   → 用户: "好的，全部执行"

3. [输出 1] 初步分析报告
   → 代码扫描发现 5 个 P0 + 8 个 P1 案例
   → 评估: 绑核(P0)、通信(P1)、代码修复(P1)、异步化(P2)
   → 预计全流程收益: ~60%（16.24s → ~6.5s）

4. ⚠️ 请用户确认 → 用户: "确认，继续"

5. [输出 2] 代码修改（按优先级执行）
   → 绑核配置: 4 段分配方案 2-4-4-10
   → 通信参数: HCCL_ALGO + bucket_cap_mb
   → 低效代码修复: R1 去设备往返、R2 批量 to_device、R3 defaultdict
   → 数据预处理: NoneDataPreprocessor + async_prefetch
   → 修改 3 个文件、5 处代码

6. ⚠️ 请用户确认 → 用户: "确认修改"

7. [输出 3] 迭代训练验证
   → 基线训练 300 步: 16.24s
   → 方案 1（绑核）: 9.25s（线性度 57%→80%）
   → 方案 2（+通信显存）: 8.69s（线性度 80%→84%）
   → 方案 3（+代码修复）: 7.98s（↓8.2%）
   → 方案 4（+异步化）: 6.53s（↓18.2%）

8. [输出 4] 性能统计对比
   → 生成 4 份对比 Excel
   → step 11~300 均值对比:
     基线 16.24s → 绑核 9.25s → 通信 8.69s → 代码 7.98s → 异步化 6.53s

9. ⚠️ 请用户确认 → 用户: "确认数据"

10. [输出 5] 最终优化报告
    → 全流程: 16.24s → 6.53s（↓60%），线性度 57% → 84%
    → 推荐方案: 全部 4 项组合
    → 最终配置已生成
```

### 示例 2：仅初步分析（输出 1）

```
用户: 帮我分析下代码，看看有什么可以优化的

Agent:
1. [Step 0] 信息收集
   → 用户: "代码在 /home/user/my_model/"
   → Agent 读取代码，自动框架检测: ✅ mmengine

2. [选择输出] Agent 推荐: "仅需输出 1（初步分析）"
   → 用户: "对，先分析看看"

3. [输出 1] 初步分析报告
   → 扫描代码，发现 3 个 P0 + 2 个 P1 案例
   → 评估:
     绑核: ✅ 适用，预计线性度提升 20%+
     通信: ⚠️ 单机训练，暂不需要
     低效代码: ✅ 发现 3 处 D2H 同步
     异步化: ✅ DataLoader 瓶颈明显
   → 输出: workdir/reports/初步分析报告.md

4. ⚠️ 用户确认
   → 用户: "好的，帮我做低效代码修复"
   → Agent: "建议追加选择输出 2+3+4（修改→验证→对比）"
```

### 示例 3：用户协助模式（模式 B）

```
用户: 帮我优化绑核，但我没有 SSH 权限

Agent:
1. [Step 0] 信息收集
   → 执行模式: B（用户协助）
   → 用户提供代码路径: D:\projects\model_factory\

2. [输出 1] 初步分析
   → 检测 CPU 拓扑（用户提供 coreinfo 输出）
   → 推荐绑核方案: 2-4-4-10

3. [输出 2] 代码修改
   → Agent 生成 diff:
     --- a/tools/dist_train.sh
     +++ b/tools/dist_train.sh
     +export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
     +export BIND_CORE_FLAG=1
   → 用户手动应用修改

4. ⚠️ 用户确认 → 用户: "已修改，怎么训练？"

5. Agent 提供训练命令:
   "请执行以下命令训练 300 步:
    bash tools/dist_train.sh configs/one_model.py 8 2>&1 | tee train.log"

6. 用户执行训练后，将日志提供给 Agent:
   用户: "训练完了，日志在 train.log"

7. [输出 4] Agent 分析日志
   → 提取 step 11~300 均值
   → 对比基线: 4.89s → 4.49s（↓8.1%）
```

### 示例 4：自定义组合（输出 1+3+5）

```
用户: 帮我做绑核优化的分析，然后验证效果，最后出报告

Agent:
1. [Step 0] 信息收集
   → SSH: train-user@10.0.0.100:30693
   → 代码: /home/train-user/model_factory/

2. [选择输出] 用户选择: 1+3+5
   → Agent: "将执行: 初步分析 → 训练验证 → 最终报告"

3. [输出 1] 初步分析
   → 绑核方案评估，推荐 4 种方案

4. [输出 3] 训练验证
   → Agent 自主执行 4 组方案训练
   → 收集 4 份日志

5. [输出 4→隐含] 性能统计
   → 生成对比 Excel

6. [输出 5] 最终报告
   → 最优方案: 2-4-4-10，收益 ↓8.1%
```

### 示例 5：会话缓存复用（续上次调优）

```
用户: 继续上次的调优

Agent:
1. 检测到 workdir/.tuning_session.json 存在且未过期
2. 展示缓存参数:
   ┌─────────────────────────────────────────┐
   │ Session: tuning_20260909_000937         │
   │ SSH:     train-user@10.0.0.100:30693     │
   │ Code:    /home/train-user/model_factory/    │
   │ Mode:    A（Agent 自主执行）              │
   │ Outputs: 1+2+3+4+5                      │
   │ Progress: 输出 1-2 已完成                │
   │ Baseline: 8.69s (after 输出2)            │
   └─────────────────────────────────────────┘
3. 询问: "是否继续使用此会话？"
   → 用户: "确认"
4. 直接从输出 3（训练验证）开始
```

### 示例 6：修改缓存参数

```
用户: 把 SSH 地址改成 10.0.0.200

Agent:
1. 更新缓存: ssh.host = 10.0.0.200
2. 提示: "SSH 地址已更新。后续训练验证将使用新的 SSH 地址。"
```

### 示例 7：只做代码修改（输出 2）

```
用户: 帮我修改数据预处理，加上异步预取

Agent:
1. [Step 0] 信息收集
   → 代码路径: D:\projects\model_factory\
   → 框架检测: ✅ mmengine ✅ MMDetection3D

2. [选择输出] 用户选择: 仅输出 2
   → Agent: "将直接修改代码，不做训练验证"

3. [输出 2] 代码修改
   → 注册 NoneDataPreprocessor
   → 实现 async_prefetch
   → 适配 forward_train
   → 修改 3 个文件

4. ⚠️ 用户确认 → 用户: "好的，我自己训练验证"
```

---

## 十一、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。


| 资源           | 路径                         | 状态    | 加载时机                          |
| -------------- | ---------------------------- | ------- | --------------------------------- |
| Skill 导入脚本 | `scripts/import_skills.py`   | ✅ 已有 | 部署 Skill 到`.claude/skills/` 时 |
| Skill 导出脚本 | `scripts/export_skills.py`   | ✅ 已有 | 从远端导出 Skill 资源时           |
| 会话管理脚本   | `scripts/session_manager.py` | ✅ 已有 | Phase 0 初始化/恢复会话缓存时     |

> **说明**：Skill 00 作为总控 Skill，主要通过调用子 Skill（01-07）的脚本来执行具体任务。
> 子 Skill 的 L3 资源通过各自的 SKILL.md 索引加载，不在本层重复索引。
