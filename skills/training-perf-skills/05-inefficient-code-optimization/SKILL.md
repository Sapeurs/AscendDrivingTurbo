---
# ============================================================
# L1 — 元数据层 (Metadata Layer)
# Agent 仅加载此层进行意图匹配，匹配成功后加载 L2 指令层
# ============================================================
name: inefficient-code-optimize
description: >
  昇腾 NPU 低效代码优化 Skill。基于 82 个真实案例的排查清单，自动扫描训练代码中的性能反模式，
  生成优化方案并按优先级排序；通过 SSH 远程训练验证每个方案的收益，迭代对比选出最优方案，
  输出量化对比报告。
  **适用范围**: 仅针对昇腾 NPU 训练优化，不适用于 GPU 训练。
  所有性能优化 Skill 均基于 NPU 环境设计和验证。

  当用户提出"低效代码排查"、"代码优化"、"性能反模式"、"NPU 代码适配"、
  "inefficient-code-optimize"时，使用当前 skill。
keywords:
  - 低效代码
  - 代码优化
  - 性能反模式
  - NPU 代码适配
  - D2H 同步
  - H2D 拷贝
  - DataLoader 优化
  - shapely 向量化
  - inefficient-code-optimize
triggers:
  - 低效代码排查
  - 代码优化
  - 性能反模式
  - NPU 代码适配
  - 代码级优化
  - D2H 同步
  - DataLoader 慢
  - inefficient-code-optimize
  - inefficient code
  - performance anti-pattern
  - code optimization
  - D2H sync
  - slow dataloader
  - NPU code adaptation
  - code-level optimization
metadata:
  category: optimization
  depends_on:
    - skill-07  # step 数据对比
    - skill-06  # 训练 DEBUG 日志框架（可选）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
---

# 低效代码优化 Skill

> **昇腾 NPU 代码级性能优化一站式 Skill**：扫描 → 排查 → 修改 → 训练验证 → 迭代对比 → 汇总报告

---


## 多 Agent 兼容

本 Skill 支持多种 AI 编码 Agent 导入使用。按目标 Agent 的格式约定放置即可，推荐路径如下：

| Agent | 格式 | 路径 | 状态 |
|-------|------|------|------|
| Claude Code / OpenCode | SKILL.md | `.claude/skills/<name>/SKILL.md` | ✅ 原生 |
| Cursor | .mdc | `.cursor/rules/<name>.mdc` | ✅ 已适配 |
| OpenAI Codex | AGENTS.md | `AGENTS.md` | ✅ 已适配 |
| Cline / Roo Code | .clinerules | `.clinerules/<name>.md` | ✅ 已适配 |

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

**违反此规则的后果：**
- 报告结论不可靠
- 可能导致选择次优方案
- 用户可能基于错误结论做出决策

---

## 一、定位与范围

### 1.1 定位

本 Skill 聚焦于 **代码级** 性能反模式的识别与修复，不涉及环境配置（HCCL/显存/绑核）。

```
┌──────────────────────────────────────────────────────────────────────────────┐
│  Skill 06 日志框架    → 注入 DEBUG 日志 + 性能分析                           │
│  Skill 01 CPU 绑核    → 绑核配置与验证                                       │
│  Skill 07 数据对比    → 训练日志解析 + Excel 对比报表                        │
│  Skill 03-memory-optimization    → 显存参数调优                              │
│  Skill 04-communication-optimization    → HCCL通信参数调优                   │
│  ★ Skill 05 低效代码  → 代码反模式扫描 + 修改 + 迭代验证                     │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 能力范围

| 能力 | 说明 |
|------|------|
| ✅ 代码扫描 | 基于 82 个案例的排查清单，扫描代码中的性能反模式 |
| ✅ 排查报告 | 生成 Top 低效代码列表、优化方案、优先级排序 |
| ✅ 代码修改 | 按优化方案修改源代码 |
| ✅ 远程训练 | 通过 SSH 在 NPU 环境执行训练，支持中途终止 |
| ✅ 日志解析 | 提取 step 11~200 单步耗时均值（集成 Skill 07） |
| ✅ 迭代验证 | 多方案自动训练对比，选出最优 |
| ✅ 汇总报告 | 最终报告含最优方案、收益量化、后续建议 |

### 1.3 职责边界

```
✅ 本 Skill 负责：
   - 代码级反模式扫描与修复
   - 远程训练执行与日志收集
   - 多方案迭代对比验证
   - 汇总报告生成

❌ 本 Skill 不负责：
   - HCCL 通信参数调优（Skill 04）
   - 显存管理参数调优（Skill 03）
   - CPU 绑核配置（Skill 01）
   - DEBUG 日志注入（Skill 06）
```

### 1.4 与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」(可选前置)
  └─ 注入 DEBUG 日志后，本 Skill 可更精确定位热点函数
  └─ 非必须：本 Skill 可独立使用，仅基于代码扫描

Skill 07「step数据对比工具」(核心依赖)
  └─ 本 Skill 的 Phase 4/5 调用 Skill 07 的 parse_training_log.py
  └─ 提取 step 11~200 均值，用于量化优化效果
  └─ 生成 Excel 对比报表

Skill 01「CPU绑核」(可选前置)
  └─ 建议先完成绑核优化，代码优化效果更准确

Skill 03「显存优化」和 Skill 04「通信优化」(独立)
  └─ 与本 Skill 独立，可并行或串行执行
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
│ reference/npu-inefficient-code-cases.md  ← 82 个案例的详细文档    │
│ scripts/remote_train.py       ← SSH 远程训练脚本        │
│ scripts/parse_log.py          ← 日志解析脚本            │
│ scripts/generate_report.py    ← 报告生成脚本            │
│ templates/scan_report_template.md      ← 排查报告模板   │
│ templates/verification_report_template.md ← 验证报告模板 │
│ verification_plan.md（Phase 3 生成产物） ← 验证方案文档  │
│ 用途: 执行具体任务时按需加载                             │
│ 加载时机: 仅在需要时加载，避免占用上下文窗口             │
└─────────────────────────────────────────────────────────┘
```

---

## 三、所需输入

### 3.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `code_path` | 待排查的源代码目录（本地或远程） | `/home/user/your_project/` |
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
| `profiling_data` | — | profiling 数据路径，用于辅助定位热点 |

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

#### 2.0 先定位耗时构成（有 profiler 时必做）

盲扫代码容易在无关紧要的地方花时间。有 profiling 数据时，先按**四类耗时**拆解，再决定扫哪里：

| 耗时类型 | 判断依据 | 本 Skill 是否负责 |
|---------|---------|------------------|
| **算子耗时** | `op_statistic.csv` 中各 OP 的 Total Time / Ratio | ✅ 第八章（算子改写与替换） |
| **Free Time** | `kernel_details.csv` / trace 中算子间的空档 | ✅ 部分（代码层面的同步、host 侧阻塞） |
| **数据准备耗时** | DataLoader 耗时 / 异步队列是否耗尽 | ⚠️ 转 Skill 02 |
| **通信等待耗时** | HCCL 算子占比、AllReduce 等待 | ⚠️ 转 Skill 04 |

判断顺序：

1. 算子耗时占比高 → 看 `op_statistic.csv` Top 5，逐个确认 `Core Type`：
   - 出现 `AI_CPU` → 优先查 8.4（advanced indexing）、8.7（解三角等专用算子）
- 出现 `SyncBatchNorm` / BN 段 `all_gather`，或 `world_size ≥ 16` → 查 8.8（分布式统计量算子替换）
   - `AI_CORE` 但 `aic_mac_ratio` < 10% → 查 8.6（batchmatmul）、8.3（小 shape matmul）
2. Free Time 占比高 → 查 8.2（冗余同步排空流水线）、1.x（D2H 反模式）
3. 两类都不高 → 瓶颈在数据/通信，转对应 Skill

> 建议在 Phase 1 就确认 `TASK_QUEUE_ENABLE=2` 已开启（算子下发优化，默认未开），
> 否则同步类问题会被放大、profiler 里的 Free Time 也会失真。

#### 2.1 扫描策略

按案例集的 8 大类 + P0/P1/P2 优先级逐条扫描。

> **实战参考**：某多任务模型在昇腾 910B 上的优化案例证明，以下三类问题
> 是最常见的代码级性能瓶颈，合计将单机 step 从 5.48s 降至 4.98s（↓9.1%）。
> 扫描时应优先关注这三类。

```bash
# ═══ 【实战最高频】P0：D2H/H2D 设备往返 ═══
# 案例 1.2：.cpu() → 计算 → .cuda()/.npu() 设备往返
# 实际案例: rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())
#   → torch.inverse 在 NPU 上走通用 LU 分解，频繁 Launch 小 Kernel
#   → .cpu().cuda() 两次 PCIe 往返，70%+ 时间浪费在调度
grep -rn "\.cpu()\..*\.cuda()\|\.cpu()\..*\.npu()" <code_path> --include="*.py"

# 重点检查 torch.inverse / torch.solve 等矩阵运算的设备往返
grep -rn "torch\.inverse\|torch\.pinv\|torch\.solve\|torch\.linalg" <code_path> --include="*.py" | grep -E "\.cpu|\.cuda|\.npu"

# ═══ 【实战最高频】P0：碎片化 H2D 拷贝 ═══
# 案例 2.1：嵌套循环逐个 to_device
# 实际案例: 三重循环中逐个调用 to_device，70+ 次独立 H2D 传输/step
#   → 每次固定事务开销 ~15μs，事务开销 >> 数据本身
#   → Python 循环穿插，无法异步 DMA，Overlap 破坏
grep -B3 "to_device\|\.to(" <code_path> --include="*.py" -rn | grep -E "for.*for"
# 检查嵌套循环中的逐个搬运
grep -rn "for.*in.*:" <code_path> --include="*.py" -A5 | grep -B3 "to_device\|\.to(.*device\|\.cuda()\|\.npu()"

# ═══ 【实战最高频】P1：CPU 端低效算法（DataLoader 阻塞源）═══
# 案例 3.x：np.where 全量扫描 O(N×G)
# 实际案例: np.where(self.flag == group_idx) 在 dict comprehension 中
#   → N=10万×G=500 → 5000 万次比较
#   → DataLoader 阻塞 → prefetch 队列耗尽
#   → Straggler 效应：慢节点拖全局，AllReduce 必须等待最慢 rank
grep -rn "np\.where.*==.*for \|np\.where.*for.*in" <code_path> --include="*.py"
# 检查 dict comprehension 中的 np.where
grep -B2 -A2 "np\.where" <code_path> --include="*.py" -rn | grep -E "\{.*for|dict.*comp"

# ═══ P0：D2H/H2D 同步反模式（其他）═══
# 案例 1.1：Python or/and/if 对 0 维 tensor
grep -rn "\.item()" <code_path> --include="*.py" | grep -v "test_"
grep -rn " or \| and \|if " <code_path> --include="*.py" | grep -E "\.isnan|\.isinf|\.isfinite"

# 案例 1.4：循环内 .item()
grep -B2 "\.item()" <code_path> --include="*.py" -rn | grep -E "for |while "

# ═══ 【GPU→NPU 迁移专项】第八章 9 个方法 ═══
# 8.1 mask 预计算：每层/每 step 重建 causal 或 additive mask
grep -rn "torch\.triu\|torch\.tril\|attn_mask\|causal_mask\|(1 - .*mask" <code_path> --include="*.py"
grep -rn "for .*layer\|for .*block\|for .*step" <code_path> --include="*.py" -A10 | grep -E "mask.*=|triu|tril"
# 8.2 冗余同步：循环内 .cpu()/.item()/.numpy()/冗余 .to()
grep -rn "\.cpu()\|\.item()\|\.numpy()\|torch\.tensor(.*device" <code_path> --include="*.py"
grep -rn "\.to(.*device)\|torch\.\(float\|half\|bfloat\)" <code_path> --include="*.py" | grep -E "for |while "
# 8.3 torch.matmul 末维为 1
grep -rn "torch\.matmul\|\.matmul(\|@ " <code_path> --include="*.py"
# 8.4 advanced indexing（布尔索引后归约）
grep -rn "\[mask\]\|\[valid\|\[.*mask.*\]" <code_path> --include="*.py"
grep -rn "\[.*mask.*\]" <code_path> --include="*.py" | grep -E "\.sum\(|\.mean\(|\.numel\("
# 8.5 Cast 往返
grep -rn "\.float()\|\.bfloat16()\|\.half()\|torch\.float" <code_path> --include="*.py"
# 8.6 batchmatmul（结合 profiler 的 aic_mac_ratio < 10% 判定）
grep -rn "matmul\|einsum\|bmm\|@" <code_path> --include="*.py" | grep -E "None, None|:, :, None"
# 8.7 解三角矩阵专用算子
grep -rn "solve_triangular\|linalg\.solve\|cholesky_solve\|lu_solve" <code_path> --include="*.py"
# 8.8 SyncBatchNorm 分布式统计量（原生 batch_norm_stats + all_gather/stack → torch_npu 原生算子）
# 触发信号：profiler 里 all_gather / Stack 出现在 BatchNorm 步频上；world_size ≥ 16 时更明显
# 落地方式：在线猴子补丁 templates/sync_batchnorm_patch.py（apply() 替换，不改模型代码）
grep -rn "SyncBatchNorm\|sync_batch_norm\|batch_norm_stats\|batch_norm_gather_stats" <code_path> --include="*.py"

# ═══ P1：算子效率 ═══
grep -rn "torch\.inverse\|torch\.pinv" <code_path> --include="*.py"
grep -rn "np\.where.*==.*for " <code_path> --include="*.py"

# ═══ P1：nn.Conv2d / nn.BatchNorm2d 循环 → TransData 转换开销（案例 3.10）═══
# 循环内逐个调用 nn.Conv2d / nn.BatchNorm2d，每轮触发 NCHW↔5HD 格式转换
# 修复：封装 cloud_conv2d/cloud_batch_norm 为 myconv2d/mybatchnorm，循环内保持 5HD 格式
grep -rn "for.*in.*:" <code_path> --include="*.py" -A10 | grep -B5 "nn\.Conv2d\|nn\.BatchNorm2d"

# ═══ P0/P1：CPU 端算法（numpy 伪向量化 / 多键排序 / 热点 Python 循环）═══
# 案例 4.6：np.vectorize 逐元素调用 Python 函数（伪向量化），标签图单样本可达秒级
#   修复：预填充 ignore_label + 掩码 + Fancy Indexing 查表
grep -rn "np\.vectorize\|np\.frompyfunc" <code_path> --include="*.py"
# 案例 4.7：np.lexsort 多键联合排序 → 线性化为一维索引 + 单趟 argsort
grep -rn "np\.lexsort" <code_path> --include="*.py"
# 案例 4.8：每样本热点纯 Python for 循环（无法向量化时）→ @nb.jit(nopython=True, cache=True)
# 重点关注 __getitem__ / 预处理函数内的 for 循环，确认循环体是否有数据依赖
grep -rn "for .* in range" <code_path> --include="*.py" -B5 | grep -E "def __getitem__|def process_|def generate"

# ═══ P1：CPU 端算法（shapely）═══
grep -rn "Point(" <code_path> --include="*.py" | grep -v "shapely.points"
grep -rn "\.contains(.*Point\|\.intersects\|\.distance" <code_path> --include="*.py"
grep -rn "STRtree" <code_path> --include="*.py"
grep -rn "copy\.deepcopy" <code_path> --include="*.py"

# ═══ P1/P0：DataLoader ═══
grep -rn "num_workers" <code_path> --include="*.py"
grep -rn "pin_memory" <code_path> --include="*.py"
grep -rn "def __getitem__" <code_path> --include="*.py"
grep -rn "def collate_fn" <code_path> --include="*.py"
grep -rn "Image\.open\|np\.load\|json\.load" <code_path> --include="*.py" | grep "__getitem__"
```

#### 2.2 高频案例速查

以下是经过实测验证的高频案例，扫描命中时应优先排查：

| # | 反模式 | 特征代码 | 根因 | 修复方案 | 实测收益 |
|---|--------|---------|------|---------|---------|
| R1 | 设备往返 | `xxx.cpu().op().cuda()` | 两次 PCIe 往返 + NPU 小 Kernel 调度风暴 | 去掉 `.cpu().cuda()`，直接在 NPU 执行 | **↓9.1%**（5.48→4.98s 的主要贡献者） |
| R2 | 碎片化 H2D | 嵌套循环中逐个 `to_device` | 70+ 次独立传输，事务开销 >> 数据量 | 合并为批量操作，1 次大批量连续传输 | 减少 PCIe 碎片，提升 DMA 效率 |
| R3 | np.where 全量扫描 | `np.where(flag == idx) for idx in range(G)` | O(N×G) 复杂度，DataLoader 阻塞 | 改用 `defaultdict(list)` 一次遍历 O(N) | 消除 Straggler 效应 |
| R4 | 布尔索引后归约 | `target[mask].float().sum()` | 随机访存落到 AI_CPU，无法向量化 | 改 `(mask.float() * target).sum()` | 同类案例 94ms→0.2ms/call |
| R5 | 循环内重复同步 | 循环里 `.cpu()` / `.item()` / 冗余 `.to()` | 每次同步排空整条流水线 | 预计算 + 延迟同步 + 循环外一次性校验 | 同步 6024→849，172.6s→9.0s |
| R6 | 退化矩阵乘 | 右矩阵末维为 1 的 `matmul` / `BatchMatMulV2` MAC<10% | cube 16×16×16 基本块喂不满 | `mul` + `sum(-1)` / `reducesum(-2)` | 单算子 27ms；整网单步 -430ms |
| R7 | 专用算子缺失 | `MatrixTriangularSolve` 走 AI_CPU | 逐行依赖的回代在 CPU 上串行 | 直接替换算子团队自研算子 | 1.05→0.7ms（33%）、70→16ms（77%） |

#### 2.3 案例匹配

对每条扫描结果，匹配到案例集中的具体案例：
- 读取 `reference/npu-inefficient-code-cases.md`（L3 资源层，按需加载）
- 按案例的问题代码模式进行匹配
- 记录：文件路径、行号、匹配案例编号、严重度

#### 2.4 生成排查报告

使用 `templates/scan_report_template.md` 模板生成报告：

```markdown
# 低效代码排查报告

## 扫描概要
- 代码路径: ...
- 扫描时间: ...
- 匹配案例数: X 个（P0: N, P1: M, P2: K）

## 🔴 P0 — 必须立即修复（按预估收益排序）

### Top 1: [案例编号] [问题名称]
- **文件**: `path/to/file.py:行号`
- **问题代码**: `rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())`
- **问题**: [问题描述]
- **根因分析**: [NPU 上的具体瓶颈机制]
- **修复方案**: [具体代码修改]
- **预估收益**: X%（参考实测：某多任务模型同类问题修复后 ↓9.1%）
- **修复成本**: 低/中/高

### Top 2: ...

## 🟡 P1 — 应尽快修复
...

## 🟢 P2 — 有时间再修
...

## 建议优化顺序
1. [Top 1 案例] — 预估收益 X%，修复成本低（实战已验证）
2. [Top 2 案例] — 预估收益 Y%，修复需较大改动
...
```

报告输出路径：`workdir/reports/低效代码排查报告.md`

---

### Phase 3：用户确认节点 ⚠️

> **⚠️ 必须等待用户确认后才能继续**

展示以下信息供用户确认：

```
═══════════════════════════════════════════════════════
               低效代码优化 — 任务确认
═══════════════════════════════════════════════════════

📍 环境信息
  SSH:     train-user@10.0.0.100:30693
  代码:    /home/train-user/your_project/
  NPU:     910B × 8
  训练命令: bash tools/train.sh ...

📊 排查结果概要
  P0 案例: 5 个（预估总收益 20-30%）
  P1 案例: 12 个（预估总收益 11-17%）
  P2 案例: 3 个（预估总收益 < 3%）

📋 验证计划
  方案 1: 修复 [R1] 设备往返 — torch.inverse .cpu().cuda() → 直接在 NPU 执行 → 训练 200 步
  方案 2: 修复 [R2] 碎片化 H2D — 嵌套循环 to_device → 批量操作 → 训练 200 步
  方案 3: 修复 [R3] np.where 全量扫描 → defaultdict 一次遍历 → 训练 200 步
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
  │   ├─ 按方案修改源代码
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

使用 `scripts/remote_train.py` 执行远程训练：

```bash
# 启动训练（后台运行）
python ${SKILL_DIR}/scripts/remote_train.py \
  --ssh-host 10.0.0.100 \
  --ssh-port 30693 \
  --ssh-user train-user \
  --ssh-key /path/to/pem \
  --train-cmd "bash tools/train.sh configs/... 8" \
  --work-dir /home/train-user/your_project/ \
  --log-dir /home/train-user/logs/ \
  --target-steps 200 \
  --local-log-dir ./logs/ \
  --timeout 7200
```

**脚本功能**：
1. SSH 连接并启动训练（nohup 后台运行）
2. 轮询监控训练日志，检查当前步数
3. 达到目标步数后，终止训练进程（kill）
4. SCP 取回日志到本地
5. 超时保护（默认 2 小时）

**监控输出**（与 `scripts/remote_train.py` 实际打印一致；以某多任务模型实战基线 5.48s 为例）：
```
============================================================
  远程训练执行
  SSH:        train-user@10.0.0.100:30693
  工作目录:   /home/train-user/your_project/
  训练命令:   bash tools/train.sh configs/... 8
  日志目录:   /home/train-user/logs/
  目标步数:   200
  超时:       7200s
============================================================
[INFO] 验证 SSH 连接...
[INFO] SSH 连接成功
[INFO] 启动训练...
[INFO] 训练已启动，PID=12345
[INFO] 等待训练日志出现...
[INFO] 找到日志: /home/train-user/logs/train_20260908_143022.log
[INFO] 开始监控训练进度（目标: 200 步）...
[INFO] Step 10/200, time=5.73s (预热中)
[INFO] Step 20/200, time=5.50s
[INFO] Step 100/200, time=5.48s
[INFO] Step 200/200, time=5.47s (完成)
[INFO] 达到目标步数 200!
[INFO] 终止训练进程...
[INFO] 已终止进程 PID=12345
[INFO] 取回日志: ./logs/20260908_145012_train_20260908_143022.log
[INFO] 日志大小: 2.3MB
============================================================
  训练完成!
  目标步数: 200
  实际耗时: 1189s (19.8min)
  本地日志: ./logs/20260908_145012_train_20260908_143022.log
============================================================
```

> 说明：进度行按 `target_steps // 20` 的间隔打印（200 步即每 10 步一行），step ≤ 10 标注"(预热中)"、达到目标步数标注"(完成)"，中间无标注；取回日志按 `{时间戳}_{远端文件名}` 命名落地。`remote_train.py` 本身**不输出** step 11~200 均值，均值由 `parse_log.py` 解析得到（见 4.3）。

#### 4.3 日志解析与对比

使用 `scripts/parse_log.py` 提取关键指标：

```bash
# 单日志解析
python ${SKILL_DIR}/scripts/parse_log.py \
  --log ./logs/train_20260908_143022.log \
  --skill07-dir ${SKILL07_DIR} \
  --skip 10 --max-step 200 \
  --output ./logs/stats_baseline.json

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

#### 4.4 方案组合策略

验证方案按以下顺序排列：

| 阶段 | 策略 | 目的 |
|------|------|------|
| 1. 单项修复 | 逐个修复 Top P0 案例 | 确定每个案例的实际收益 |
| 2. 组合修复 | 同时修复 Top 3~5 案例 | 验证叠加收益 |
| 3. 最优确认 | 回退收益低的修复，保留收益高的 | 确定最终方案 |

> **实战参考**：某多任务模型的验证过程展示了典型方案对比模式：
> - 方案 R1（去设备往返）：`rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())` → `rotation.matmul(torch.inverse(intrinsic))`
>   - 实测收益：1 机 5.48s → 4.98s（↓9.1%），8 机 6.51s → 5.90s（↓9.4%）
> - 方案 R2（批量 to_device）：三重循环逐个搬运 → 合并为批量操作
>   - 实测收益：减少 PCIe 碎片，与 R1 组合后进一步提升
> - 方案 R3（defaultdict 替代 np.where）：O(N×G) → O(N)
>   - 实测收益：消除 Straggler 效应，多机各 rank 进度更均衡
> - 组合修复（R1+R2+R3）：三项叠加，单机 step 从 5.48s 降至 4.98s

**提前终止条件**：
- 某方案收益 < 0.5% → 标记为低收益，后续不再组合
- 某方案导致训练不稳定（loss 异常）→ 立即回退
- 累计收益已达目标 → 可选提前结束

---

### Phase 5：汇总报告

迭代验证完成后，生成最终汇总报告：

使用 `templates/verification_report_template.md` 模板，或通过 `scripts/generate_report.py` 自动生成：

```bash
python ${SKILL_DIR}/scripts/generate_report.py \
  --baseline-log ./logs/baseline.log \
  --results-dir ./logs/ \
  --output ./reports/低效代码优化汇总报告.md
```

**汇总报告内容**（以某多任务模型实战数据为例）：

```markdown
# 低效代码优化 — 汇总报告

## 概要
- 扫描案例: X 个
- 验证方案: Y 个
- 总训练次数: Z 次
- 总训练时间: T 小时

## 方案对比

| 方案 | 修复内容 | step 11~200 均值 | 收益 | vs 预估 | 结论 |
|------|---------|-----------------|------|---------|------|
| 基线 | — | 5.48s | — | — | — |
| R1 | 去设备往返 (torch.inverse .cpu().cuda()) | 4.98s | ↓9.1% | — | ✅ 保留 |
| R2 | 批量 to_device (合并嵌套循环) | 5.46s | ↓0.4% | — | ✅ 保留（价值在减少 PCIe 碎片化传输） |
| R3 | defaultdict 替代 np.where | 5.45s | ↓0.5% | — | ✅ 保留（价值在消除 Straggler） |
| 组合 | R1+R2+R3 | 4.98s | ↓9.1% | — | ★ 最优 |

> 注：收益一律 = 1 − 该行均值 / 基线均值（5.48s）；组合行不会差于最优单行。以上为某多任务模型实战数据示例：单机收益几乎全部由 R1 贡献，R2/R3 的单机增量小，其价值主要体现在多机场景（8 机：6.51s → 5.90s，↓9.4%，各 rank 进度更均衡）。

## 单机 vs 多机对比

| 指标 | 优化前 | 优化后 | 收益 |
|------|--------|--------|------|
| 1 机 step 耗时 | 5.48s | 4.98s | ↓9.1% |
| 8 机 step 耗时 | 6.51s | 5.90s | ↓9.4% |
| 8 机线性度 | 84.2% | 84.4% | +0.2pp |

## ★ 最优方案
- 修复内容:
  1. 去掉 torch.inverse 的 .cpu().cuda() 设备往返，直接在 NPU 执行
  2. 将嵌套循环的逐个 to_device 合并为批量操作
  3. 将 np.where 全量扫描改为 defaultdict 一次遍历 O(N)
- 综合收益: 单机 ↓9.1%（5.48s → 4.98s），8 机 ↓9.4%
- 关键改善:
  - 减少 H2D/D2H 搬运和小算子下发
  - PCIe 带宽利用率提升（批量传输替代碎片化传输）
  - 消除 Straggler 效应（各 rank 进度更均衡）
- 建议: ✅ 强烈建议实施（收益 > 5%）

## 是否有必要修改？
- 收益 > 5%: ✅ 建议修改（某多任务模型实测 9.1%，远超阈值）
- 收益 2-5%: ⚠️ 根据项目时间安排决定
- 收益 < 2%: ❌ 暂不建议修改

## 进一步建议
- [基于验证结果给出的额外优化建议]
- [需要用户确认是否继续执行的方案]
- NPU 适配注意事项：
  - NPU 缺乏海量线程掩盖 → 小算子调度开销更敏感
  - ARM CPU 搬运能力弱于 X86 → 碎片化传输代价更大
  - 部分算子（如 torch.inverse）在 NPU 上走通用路径 → 设备往返代价被放大
```

报告输出路径：`workdir/reports/低效代码优化汇总报告.md`

---

### Phase 6：后续建议

汇总报告输出后：

1. **展示最优方案** 和收益数据
2. **给出后续建议**：
   - 是否还有其他可优化的代码点
   - 是否需要与其他 Skill（02/04）联合优化
   - 是否需要更长时间（如 1000 步）的验证
3. **等待用户确认** 是否执行新一轮优化

---

## 六、训练终止能力

本 Skill 提供完整的训练生命周期管理：

### 6.1 正常终止

训练达到目标步数后自动终止：

> **⚠️ 必须使用健壮进程清理流程**，详见 Skill 01 §3.4「健壮进程清理流程」。
> 简单的 `kill` 只杀父进程，worker 变成孤儿进程继续持有端口，导致下一次训练启动失败。

```bash
# ❌ 错误做法：只杀父进程，worker 未清理
ssh ... "kill \$(ps aux | grep 'train' | grep -v grep | awk '{print \$2}')"

# ✅ 正确做法：健壮清理流程（杀全部 + 验证 + 等待端口释放）
ssh {user}@{host} 'pkill -9 -f "train" 2>/dev/null; pkill -9 -f "torchrun" 2>/dev/null; pkill -9 -f "python.*train" 2>/dev/null'
sleep 5
# 验证进程已死亡
REMAINING=$(ssh {user}@{host} 'pgrep -f "train|torchrun" 2>/dev/null | wc -l')
[ "$REMAINING" -gt 0 ] && ssh {user}@{host} 'pgrep -f "train|torchrun" | xargs kill -9 2>/dev/null'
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
| 案例集文档 | `reference/npu-inefficient-code-cases.md` | ✅ 已有 | Phase 2 代码扫描时 |
| 远程训练脚本 | `scripts/remote_train.py` | ✅ 已有 | Phase 4 训练执行时 |
| 日志解析脚本 | `scripts/parse_log.py` | ✅ 已有 | Phase 4 日志分析时 |
| 报告生成脚本 | `scripts/generate_report.py` | ✅ 已有 | Phase 5 生成报告时 |
| 排查报告模板 | `templates/scan_report_template.md` | ✅ 已有 | Phase 2 生成报告时 |
| 验证报告模板 | `templates/verification_report_template.md` | ✅ 已有 | Phase 5 生成报告时 |
| SyncBN 猴子补丁参考代码 | `templates/sync_batchnorm_patch.py` | ✅ 已有 | 案例 8.8 落地时：`apply()` 在线替换 / `--self-test` 自检 |
| 验证方案文档 | `workdir/reports/verification_plan.md` | Phase 3 生成产物 | Phase 3 用户确认时 |
| 实战案例参考 | 本文件「附录 A」 | ✅ 已有 | Phase 2 扫描 + Phase 4 验证时，作为实测收益参照 |

---

## 九、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| 排查报告 | `workdir/reports/低效代码排查报告.md` | Phase 2 输出 |
| 修改记录 | `workdir/reports/代码修改记录.md` | 每次修改的 diff |
| 训练日志 | `workdir/logs/` | 所有训练日志 |
| 对比 Excel | `workdir/reports/compare_方案N.xlsx` | 每个方案的对比报表 |
| 汇总报告 | `workdir/reports/低效代码优化汇总报告.md` | Phase 5 最终输出 |

---

## 十、示例交互

### 示例 1：完整流程（某多任务模型实战）

```
用户: 帮我排查一下某多任务模型的代码优化空间

Agent:
1. [Phase 1] 收集信息... SSH 连接... NPU 910B × 8 检测 OK
2. [Phase 2] 扫描代码... 发现 3 个 P0 案例匹配
   → 生成排查报告:
     🔴 R1: torch.inverse(intrinsic.cpu()).cuda() — 设备往返 + Kernel 调度风暴
     🔴 R2: 三重循环逐个 to_device — 70+ 次碎片化 H2D
     🟡 R3: np.where(flag == idx) for idx in range(G) — O(N×G) 全量扫描
3. [Phase 3] 展示任务清单，请用户确认
   → 用户: "先做 R1 和 R3，这两个看起来收益最大"
4. [Phase 4] 迭代验证:
   → 基线: 1 机 5.48s, 8 机 6.51s
   → R1 修复 (去设备往返): 1 机 4.98s (↓9.1%), 8 机 5.90s (↓9.4%)
   → R3 修复 (defaultdict 替代 np.where): Straggler 消除，rank 进度均衡
   → R1+R3 组合: 8 机线性度 84.2% → 84.4%
5. [Phase 5] 汇总报告:
   → 最优方案: R1+R2+R3 组合修复
   → 实测收益: 单机 5.48s → 4.98s (↓9.1%)，8 机 6.51s → 5.90s (↓9.4%)
   → 关键改善: 减少 H2D/D2H 搬运，消除 Straggler 效应
6. [Phase 6] 后续建议:
   → DataLoader 相关案例 (7.20/7.24) 还有优化空间，是否继续？
```

### 示例 2：仅扫描

```
用户: 帮我扫描一下代码中有哪些低效写法

Agent:
1. [Phase 1] 收集代码路径
2. [Phase 2] 扫描代码，发现以下问题:
   🔴 设备往返: torch.inverse(intrinsic.cpu()).cuda()
   🔴 碎片化 H2D: 三重循环逐个 to_device (70+ 次/step)
   🟡 np.where 扫描: np.where(flag==idx) O(N×G)
   → 生成排查报告，不做训练验证
```

### 示例 3：指定方案验证

```
用户: 我已经把 torch.inverse(intrinsic.cpu()).cuda() 改成了 torch.inverse(intrinsic)，帮我验证效果

Agent:
1. [Phase 1] 收集 SSH 信息和训练命令
2. [Phase 4] 直接训练验证:
   → 基线: 5.48s
   → 修复后: 4.98s
   → 收益: ↓9.1%（5.48 → 4.98s）
   → 8 机验证: 6.51s → 5.90s（↓9.4%）
3. [Phase 5] 生成对比报告
   → 结论: ✅ 强烈建议保留此修改
```

---

## 附录 A：实战案例参考 — 某多任务大模型 NPU 代码适配优化

> 本附录记录某多任务大模型在昇腾 910B 平台上的完整代码优化过程，
> 作为本 Skill 工作流的实战参照。所有数据均为实测值。

### A.1 背景

| 项目 | 说明 |
|------|------|
| 模型 | 某多任务大模型（BEV 3D 检测 + Map） |
| 平台 | 昇腾 910B × 8（单机）/ × 64（8 机） |
| 框架 | mmengine + mmdeploy |
| 基线耗时 | 1 机 5.48s/step，8 机 6.51s/step |
| 8 机线性度 | 84.2%（5.48 ÷ 6.51） |

### A.2 三大代码级问题

#### 问题 1：设备往返 + Kernel 调度风暴（torch.inverse）

**原始代码**（`view_transform.py`）：

```python
# ❌ 原始写法：.cpu() → 计算 → .cuda()，两次 PCIe 设备往返
combine = rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())
```

**NPU 上的瓶颈机制**：
1. **两次 PCIe 设备往返**：`.cpu()` 将数据从 NPU 搬到 CPU，计算完再 `.cuda()` 搬回
2. **通用 LU 分解 → 多个小 Kernel 频繁 Launch**：`torch.inverse` 在 NPU 上未走专用路径
3. **NPU 缺乏海量线程掩盖 → AI Core 利用率极低**：70%+ 时间浪费在调度开销和中间结果读写

**修复代码**：

```python
# ✅ 修复后：去掉 .cpu().cuda()，直接在 NPU 上执行
combine = rotation.matmul(torch.inverse(intrinsic))
```

**备选方案对比**：

| 方案 | 代码 | 结论 |
|------|------|------|
| case1（原始） | `rotation.matmul(torch.inverse(intrinsic.cpu()).cuda())` | CPU 计算 + 两次设备往返，效率最低 |
| **case2（采用）** | `rotation.matmul(torch.inverse(intrinsic))` | 去掉设备往返，直接在 NPU 执行 ✅ |
| case3 | `rotation.matmul(ad_driving.npu_inverse_matrix(intrinsic))` | NPU 专用算子，精度 OK 但 shape 不兼容 |

#### 问题 2：碎片化 H2D 拷贝导致 PCIe 拥堵（嵌套循环 to_device）

**原始代码**（`model_main.py`）：

```python
# ❌ 原始写法：三重循环逐个搬运
for meta in batch['img_metas']:
    task_fields = meta.metainfo['seq_targets']
    for key, value in task_fields.items():
        if isinstance(value, list):
            for item in value:
                grouped[key].append(to_device(item, device))
```

**NPU 上的瓶颈机制**：
1. **三重循环 → 70+ 次独立 H2D 传输/step**
2. **每次固定事务开销 ~15μs → 事务开销 >> 数据本身**
3. **Python 循环穿插 → 无法异步 DMA → Overlap 破坏**

**修复方案**：将多重循环中的逐个 `to_device` 合并为批量操作，1 次大批量连续传输。

#### 问题 3：CPU 端低效算法引发"长尾节点"（np.where 全量扫描）

**原始代码**：

```python
# ❌ 原始写法：逐组全量扫描 O(N×G)
self.group_idx_to_sample_idxs = {
    group_idx: np.where(self.flag == group_idx)[0].tolist()
    for group_idx in range(self.groups_num)
}
```

**NPU 上的瓶颈机制**：
1. **O(N×G) 复杂度**：N=10万 × G=500 → 5000 万次比较
2. **DataLoader 阻塞**：CPU 无法及时为 NPU 提供数据
3. **Straggler 效应**：慢节点拖全局，AllReduce 必须等待最慢 rank

| Rank | 修复前 Step 耗时 | 状态 |
|------|-----------------|------|
| Rank 0 | 5.1s | ✓ 正常 |
| Rank 1 | 5.0s | ✓ 正常 |
| Rank 6 | **8.4s** | ← Straggler（拖慢全局） |

**修复代码**：

```python
# ✅ 修复后：defaultdict 一次遍历 O(N)
from collections import defaultdict
self.group_idx_to_sample_idxs = defaultdict(list)
for idx, flag_val in enumerate(self.flag):
    if 0 <= flag_val < self.groups_num:
        self.group_idx_to_sample_idxs[flag_val].append(idx)
```

### A.3 优化效果

#### 性能对比

| 指标 | 优化前 | 优化后 | 收益 |
|------|--------|--------|------|
| 1 机 step 耗时 | 5.48s | **4.98s** | **↓9.1%** |
| 8 机 step 耗时 | 6.51s | **5.90s** | **↓9.4%** |
| 8 机线性度 | 84.2% | **84.4%** | +0.2pp |

#### 关键改善

- **减少 H2D/D2H 搬运和小算子下发**：去掉设备往返，减少 PCIe 碎片化传输
- **PCIe 带宽利用率提升**：批量传输替代逐个 to_device
- **消除 Straggler 效应**：defaultdict O(N) 替代 np.where O(N×G)，各 rank 进度更均衡

### A.4 NPU 代码适配经验总结

#### 调优流程

```
1. 使用 profiling 定位代码级热点（带 stack 的 profiling）
2. 检查是否存在设备往返（.cpu()/.cuda()/.npu()）
3. 检查是否存在碎片化 to_device 调用（嵌套循环逐个搬运）
4. 检查是否存在低效 numpy 操作（np.where 全量扫描等）
5. 检查是否存在 NPU 上不高效的算子（torch.inverse 等）
6. 逐项优化后重新 profiling 验证
```

#### NPU vs GPU 关键差异

| 差异点 | GPU (CUDA) | NPU (Ascend 910B) |
|--------|-----------|-------------------|
| CPU 架构 | X86 | ARM |
| 算子生态 | cuDNN/cuBLAS 成熟 | 部分算子仍需适配 |
| 小算子效率 | 海量线程掩盖开销 | 调度开销更敏感，AI Core 利用率易受小算子影响 |
| 设备间搬运 | PCIe 带宽较充裕 | ARM CPU 搬运能力相对较弱，碎片化传输开销更大 |

#### 通用建议

| 建议 | 说明 |
|------|------|
| **避免设备往返** | 不要在 `.cpu()` 和 `.cuda()`/`.npu()` 之间反复搬运 |
| **合并 to_device** | 将多重循环的逐个 `to_device` 合并为批量操作 |
| **替换低效算子** | `where`/`nonzero` 等算子在 NPU 上效率不高 |
| **避免 numpy 全量扫描** | 用 `defaultdict` 一次遍历替代 `np.where` 逐组扫描 |
| **profiling 驱动** | 通过 MindStudio Insight 定位具体耗时代码段 |
