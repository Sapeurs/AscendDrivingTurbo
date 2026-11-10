---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "loss-graph-check"
description: |
  分布式训练 Loss 反向图一致性检测 Skill。面向昇腾 NPU / NVIDIA GPU 分布式训练，
  自动检测各 rank 间 loss 计算不一致（反向断图 / 前向 loss 缺失）问题，
  定位 HCCL 通信超时 / 训练卡死的根因。

  **核心能力**:
    - 反向图断裂检测（断图）：某卡因数据缺失导致 loss 计算分支不同，
      各 rank 的 gradFn 不一致；若该 loss 独占参数，反向集合通信缺少对端，
      引发 HCCL 超时 / 训练卡死
    - 前向 loss 缺失检测：某卡前向未产出某项 loss（FORWARD_NOT_PRODUCED），
      说明各 rank 的数据或计算分支不一致
    - 环境变量零侵入开关：NPU_CHECK_GRAPH_CONSISTENCY_STEP 控制检测 step，
      未设置时每个 step 都检测；可长期留在训练脚本中

  **适用范围**: 昇腾 NPU 和 NVIDIA GPU 分布式训练均可使用。

  当用户提出"HCCL 超时"、"训练卡死"、"反向断图"、"loss 不一致"、
  "分布式训练 hang"、"rank 分支不一致"、"loss-graph-check"时，使用当前 skill。

  其他 Skill 可基于本 Skill 扩展：
    - Skill 06「训练DEBUG日志框架」可联合使用，先用本 Skill 定位断图 rank，
      再用 Skill 06 注入日志精确定位热点函数
    - Skill 07「step数据对比工具」可在断图修复后对比前后性能
keywords:
  - HCCL超时
  - 训练卡死
  - 训练hang
  - 反向断图
  - 断图检测
  - loss不一致
  - loss缺失
  - gradFn不一致
  - rank分支不一致
  - 分布式训练
  - DDP
  - loss_graph_check
  - 反向图一致性
  - 前向loss缺失
  - FORWARD_NOT_PRODUCED
  - BROKEN
triggers:
  - HCCL超时
  - 训练卡死
  - 训练hang
  - 反向断图
  - 断图
  - loss不一致
  - loss缺失
  - gradFn不一致
  - rank分支不一致
  - 分布式训练卡死
  - 分布式训练hang
  - loss-graph-check
  - HCCL timeout
  - training hang
  - training stuck
  - backward graph broken
  - loss mismatch
  - loss missing
  - gradFn mismatch
  - rank branch inconsistency
  - distributed training debug
  - DDP debug
  - FORWARD_NOT_PRODUCED
  - BROKEN GRAPH
compatibility:
  frameworks:
    - mmengine >= 0.7.0
    - PyTorch >= 2.0 (DistributedDataParallel)
    - 任意使用 loss dict 的训练框架
  hardware:
    - Huawei Ascend NPU (560T / 752T / 910B)
    - NVIDIA GPU (A100 / H100)
  python: ">= 3.8"
  distributed:
    - torch.distributed (DDP)
    - torch.npu.distributed (HCCL)
metadata:
  category: diagnostic
  depends_on: []
  related_skills:
    - skill-06  # 训练 DEBUG 日志框架（联合使用）
    - skill-07  # step 数据对比工具（修复后对比）
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# 分布式训练 Loss 反向图一致性检测 — 操作手册

> **适用场景**: 分布式训练中 HCCL 通信超时 / 训练卡死 / 各 rank loss 计算不一致的诊断
> **核心能力**: 代码扫描 → 工具集成 → 训练检测 → 根因定位 → 修复建议

> **定位**: 独立的基础诊断 Skill。可在任何使用 loss dict 的分布式训练工程中
> 直接集成检测工具、运行训练、分析诊断输出、定位根因。无需依赖其他 Skill 即可完整运行。
>
> **核心工具**: `tools/loss_graph_check.py` — 环境变量驱动的零侵入检测工具，
> 通过 `dist.all_gather_object` 聚合各 rank 的 loss gradFn 信息，对比判定断图。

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

### 禁止提前输出诊断结论

**绝对禁止以下行为：**
- ❌ 在训练检测未完成（未达到检测 step 或未取回日志）时输出"诊断结论"
- ❌ 在未分析 BROKEN 输出的各 rank 对比表时给出根因
- ❌ 使用"疑似断图"等模糊表述来掩盖未完成状态
- ❌ 跳过根因定位步骤直接建议修改代码

**正确做法：**
- ✅ 严格按照 Phase 1 → 2 → 3 → 4 → 5 顺序完成所有阶段
- ✅ Phase 3 训练检测完成后，必须分析完整的 BROKEN 对比表
- ✅ Phase 4 根因定位必须基于各 rank 的 gradFn / val 对比数据
- ✅ 如果未检测到 BROKEN，明确说明"未发现断图"并给出后续排查方向

### Phase 完成检查点

在每个 Phase 完成后，必须确认以下条件全部满足才能进入下一个 Phase：

```markdown
□ Phase 1: 代码扫描完成
  - loss dict 结构已分析（loss_key 列表、各 loss 归属模块）
  - loss_module_map 已构建
  - 训练循环插入位置已确定

□ Phase 2: 工具集成完成
  - loss_graph_check.py 已复制到工程目录
  - 训练脚本已插入 check_loss_graph_consistency 调用
  - 语法检查通过，小步测试无报错

□ Phase 3: 训练检测完成
  - SSH 连接正常，训练已启动
  - 达到检测 step（NPU_CHECK_GRAPH_CONSISTENCY_STEP）
  - 训练日志已取回本地
  - 日志中包含完整的 BROKEN 对比表（如有断图）或无 BROKEN 输出

□ Phase 4: 根因定位完成
  - BROKEN 对比表已逐 rank 分析
  - 断图 loss_key 的归属模块已确认
  - 根因已定位（数据缺失 / 分支不一致 / loss 计算逻辑差异）

□ Phase 5: 修复建议已给出
  - 修复方案已基于根因给出
  - 修复后的验证方案已制定
```

**只有所有检查项都满足，才能生成最终诊断报告。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| Phase | 任务 | 状态 | 完成度 | 关键产出 | 备注 |
|-------|------|------|--------|---------|------|
| Phase 1 | 代码扫描 | ❌/⏳/✅ | 0-100% | loss_module_map | — |
| Phase 2 | 工具集成 | ❌/⏳/✅ | 0-100% | 修改后的训练脚本 | — |
| Phase 3 | 训练检测 | ❌/⏳/✅ | 0-100% | 训练日志（含BROKEN输出） | — |
| Phase 4 | 根因定位 | ❌/⏳/✅ | 0-100% | 根因分析报告 | — |
| Phase 5 | 修复建议 | ❌/⏳/✅ | 0-100% | 修复方案 + 验证计划 | — |
```

**规则：**
1. 每完成一个 Phase 后，必须更新状态表
2. 在生成最终报告前，必须检查状态表，确认所有必选 Phase 都已完成
3. 如果有 Phase 未完成，必须继续执行，不能生成最终报告

### 报告生成前置条件

**在生成最终诊断报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Phase 1 已完成 | □ | loss_module_map 已构建 |
| Phase 2 已完成 | □ | 工具已集成到训练脚本 |
| Phase 3 已完成 | □ | 训练日志已取回，含检测输出 |
| Phase 4 已完成 | □ | 根因已定位（或确认无断图） |
| 修复建议已给出 | □ | 基于根因给出具体修复方案 |

**如果任何一项未满足：**
- ❌ **禁止生成最终诊断报告**
- ❌ **禁止输出"初步结论"或"疑似断图"**
- ✅ **必须回到未完成的 Phase 继续执行**

---

## 一、问题背景与原理

### 1.1 什么是反向断图

分布式训练中，各 rank 的前向计算应产出相同的 loss 结构。当某 rank 因
**数据缺失**或**计算分支不同**导致 loss 计算路径不一致时，各 rank 的
`grad_fn`（反向图节点）会出现差异——这就是**反向图断裂（断图）**。

```
正常情况（各 rank 一致）:
  rank0: loss_dict = {loss_cls: tensor(grad_fn=...), loss_reg: tensor(grad_fn=...)}
  rank1: loss_dict = {loss_cls: tensor(grad_fn=...), loss_reg: tensor(grad_fn=...)}
  → 各 rank gradFn 一致 → DDP allreduce 正常

断图情况（各 rank 不一致）:
  rank0: loss_dict = {loss_cls: tensor(grad_fn=...), loss_reg: tensor(grad_fn=...)}
  rank1: loss_dict = {loss_cls: tensor(grad_fn=...), loss_reg: None}  ← loss_reg 断图
  → rank0 的 loss_reg 反向需要 allreduce，rank1 没有 → HCCL 等待超时 → 训练卡死
```

### 1.2 断图的两种表现

| 类型 | 特征 | 检测标记 | 影响 |
|------|------|----------|------|
| **反向图断裂** | 同一 loss_key 在部分 rank 上 `grad_fn=None`，其余 rank 正常 | `BROKEN` | 若该 loss 独占参数 → HCCL 超时/卡死；若共享参数 → 反向可完成但业务逻辑不严谨 |
| **前向 loss 缺失** | 某 rank 完全缺失某 loss_key（前向未产出） | `FORWARD_NOT_PRODUCED` | 各 rank 数据/计算分支不一致 |

### 1.3 断图的常见根因

| 根因类型 | 典型场景 | 代码特征 |
|---------|---------|---------|
| **数据缺失** | 某些样本缺少特定标注（如无车道线/无地图目标） | `if targets is None: return empty_loss` |
| **条件分支** | 不同 rank 的 batch 触发不同 loss 计算路径 | `if num_positives > 0: loss = ... else: loss = zero` |
| **动态 shape** | 某些 rank 的 batch shape 为 0，导致 loss 不产生 grad_fn | `loss = F.cross_entropy(logits, targets) # targets 为空` |
| **前向跳过** | 某些 head 在特定条件下不计算 loss | `if self.training and has_map: loss_map = ...` |
| **DDP 参数不匹配** | 各 rank 的模型参数被不同 loss 使用 | `find_unused_parameters=True` 但仍有隐性断图 |

### 1.4 BROKEN 不必然导致训练卡死

> **重要说明**: 检测到 BROKEN 不意味着训练一定会卡死。

- 如果断裂的 loss 与其他 loss **共享参数**（同一组模型参数被多个 loss 引用），
  反向仍可正常完成（allreduce 有对端）
- 如果断裂的 loss **独占参数**（只有该 loss 梯度更新某些参数），
  反向集合通信缺少对端 → HCCL 等待 → 超时/卡死

**无论是否卡死，BROKEN 都意味着各 rank 分支不一致，属于业务逻辑问题，建议排查。**

---

## 二、Skill 总体流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│            Loss 反向图一致性检测 — 五阶段流程                              │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Phase 1: 代码扫描与 loss 结构分析                                        │
│    └─ 扫描训练代码，分析 loss dict 结构                                    │
│    └─ 构建 loss_module_map（每个 loss_key → 归属模块名）                   │
│    └─ 确定训练循环中的插入位置（loss 计算后、反向传播前）                     │
│    └─ 输出: loss_module_map + 插入位置方案                                 │
│                              ↓                                           │
│  Phase 2: 工具集成                                                        │
│    └─ 复制 loss_graph_check.py 到工程目录                                  │
│    └─ 在训练脚本中插入 check_loss_graph_consistency 调用                    │
│    └─ 设置环境变量 NPU_CHECK_GRAPH_CONSISTENCY_STEP                        │
│    └─ 语法检查 + 小步测试                                                  │
│    └─ 输出: 修改后的训练脚本                                               │
│                              ↓                                           │
│  Phase 3: SSH 远程训练检测                                                 │
│    └─ 连接 NPU/GPU 环境，启动训练                                          │
│    └─ 等待到达检测 step                                                    │
│    └─ 取回训练日志（含 BROKEN 诊断输出）                                    │
│    └─ 输出: 训练日志文件                                                   │
│                              ↓                                           │
│  Phase 4: 根因定位                                                        │
│    └─ 解析 BROKEN 对比表（各 rank 的 mod/rg/gf/val）                       │
│    └─ 定位断图 loss_key 的归属模块                                         │
│    └─ 分析根因（数据缺失/分支不一致/动态shape/前向跳过）                      │
│    └─ 输出: 根因分析报告                                                   │
│                              ↓                                           │
│  Phase 5: 修复建议与验证                                                   │
│    └─ 基于根因给出修复方案                                                  │
│    └─ 制定修复后的验证计划                                                  │
│    └─ 输出: 修复方案 + 验证计划                                            │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 三、Phase 1：代码扫描与 loss 结构分析

### 3.1 信息收集

向用户确认：

| 信息项 | 必需 | 说明 |
|--------|------|------|
| 代码路径 | ✅ | 本地或远程的工程根目录 |
| SSH 连接信息 | ⚠️ | 远程训练时需要 |
| 训练启动命令 | ⚠️ | 远程训练时需要 |
| HCCL 超时/卡死现象 | ✅ | 用户描述的问题现象（何时卡、卡在哪步） |
| 已有的排查信息 | ⚠️ | 用户已做的排查（如已排除通信配置问题） |

### 3.2 框架检测

```bash
# 检测训练框架
grep -rn "import mmengine\|from mmengine" <code_path> --include="*.py" | head -5

# 检测 DDP 使用
grep -rn "DistributedDataParallel\|MMDistributedDataParallel" <code_path> --include="*.py"

# 检测分布式初始化
grep -rn "dist.init_process_group\|init_dist" <code_path> --include="*.py"

# 检测已有的 loss 一致性检查
grep -rn "loss_graph_check\|check_loss_graph" <code_path> --include="*.py"
```

### 3.3 loss dict 结构分析

**目标**: 找到训练代码中 loss dict 的定义位置，分析其结构。

```bash
# ═══ 定位 loss 计算位置 ═══
# mmengine 框架: loss 在 loss() 或 forward_train() 中计算
grep -rn "def loss\|def forward_train\|def loss_by_feat" <code_path> --include="*.py"

# 自定义训练循环: loss 在 train_step 或训练循环中计算
grep -rn "loss_dict\|losses_dict\|loss =.*criterion\|loss =.*compute_loss" <code_path> --include="*.py"

# 检测 loss 返回结构（dict 还是单个 tensor）
grep -rn "return.*loss_dict\|return.*losses\|return.*{\".*loss" <code_path> --include="*.py"
```

**loss dict 结构示例**:

```python
# 典型 mmengine 多任务模型的 loss dict:
loss_dict = {
    'loss_cls':   loss_cls,      # 分类 loss
    'loss_reg':   loss_reg,      # 回归 loss
    'loss_map':   loss_map,      # 地图 loss
    'loss_lane':  loss_lane,     # 车道线 loss
    'loss_traj':  loss_traj,     # 轨迹 loss
}
```

### 3.4 构建 loss_module_map

**目标**: 为每个 loss_key 标注归属的子模块名，用于诊断时快速定位。

```bash
# 搜索各 head/子模块的 loss 计算代码
grep -rn "loss_cls\|loss_reg\|loss_map\|loss_lane\|loss_traj" <code_path> --include="*.py" | grep "="
```

**loss_module_map 构建规则**:

```python
# loss_module_map: {loss_key: module_name}
# module_name 是该 loss 计算所在的子模块/方法名
loss_module_map = {
    "loss_cls":   "det_head",           # 分类 loss 来自检测 head
    "loss_reg":   "det_head",           # 回归 loss 来自检测 head
    "loss_map":   "map_head",           # 地图 loss 来自地图 head
    "loss_lane":  "lane_head",          # 车道线 loss 来自车道线 head
    "loss_traj":  "plan_model",         # 轨迹 loss 来自规划模块
}
```

> **构建方法**: 逐个 loss_key 追溯其计算代码所在的类/方法，
> 取模块名作为归属标识。可使用 `templates/loss_module_map_builder.py` 辅助构建。

### 3.5 确定训练循环插入位置

**关键约束**: `check_loss_graph_consistency` 必须在 **loss 计算完成后、反向传播前** 调用，
此时各 rank 的 `grad_fn` 已生成，能准确反映反向图结构。

```bash
# 定位训练循环中的 loss → backward 调用链
grep -rn "loss_dict\|losses\|criterion\|compute_loss" <code_path>/engine/ --include="*.py" -A5
grep -rn "backward\|loss.backward\|optim_wrapper.backward\|scaler.scale.*backward" <code_path>/engine/ --include="*.py" -B5
```

**mmengine 框架的插入位置**:

mmengine 的 `train_step` 调用链为 `parse_losses → backward`，
需在 `parse_losses` 之后、`backward` 之前插入：

```python
# mmengine 标准调用链:
#   train_step:
#     data = self.data_preprocessor(data)
#     losses = self._run_forward(data)          # ← loss_dict 在此产出
#     parsed_losses = self.parse_losses(losses) # ← loss dict 被解析
#     # ★ 在此处插入 check_loss_graph_consistency ★
#     optim_wrapper.update_params(parsed_losses) # ← 反向传播在此
```

> 对于 mmengine，推荐 **monkey-patch `parse_losses`** 或在自定义 `train_step` 中插入。
> 详见 `reference/loss-graph-breakage-diagnosis-summary.md` §3。

**自定义训练循环的插入位置**:

```python
for iter_count, batch in enumerate(dataloader):
    loss_dict = forward_and_compute_loss(model, batch)  # ← loss 计算完成
    # ★ 在此处插入 ★
    check_loss_graph_consistency(loss_dict, loss_module_map, rank, world_size, iter_count)
    backward_and_update(loss_dict)                      # ← 反向传播
```

---

## 四、Phase 2：工具集成

### 4.1 复制工具到工程目录

```bash
# 从本 Skill 的 tools 目录复制 loss_graph_check.py 到用户工程
cp tools/loss_graph_check.py <user_project>/
# 或从 templates 目录复制集成模板
cp templates/train_loop_integration.py <user_project>/
```

### 4.2 集成到训练脚本

#### 方式 A：直接嵌入训练循环（推荐）

在训练循环中 loss 计算后、反向传播前插入调用：

```python
from loss_graph_check import check_loss_graph_consistency

# loss_module_map 在 Phase 1 构建
loss_module_map = {
    "loss_cls":  "det_head",
    "loss_reg":  "det_head",
    "loss_map":  "map_head",
    "loss_lane": "lane_head",
    "loss_traj": "plan_model",
}

for iter_count, batch in enumerate(dataloader):
    loss_dict = forward_and_compute_loss(model, batch)

    # ★ Loss 一致性检测（loss 计算后、反向传播前）★
    check_loss_graph_consistency(
        loss=loss_dict,
        loss_module_map=loss_module_map,
        rank=rank,
        world_size=world_size,
        iter_count=iter_count,
    )

    backward_and_update(loss_dict)
```

#### 方式 B：环境变量控制（零侵入开关）

```bash
# 指定检测 step（建议，避免每步 all_gather 的通信开销）
NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100 bash train.sh

# 不设置环境变量时，每个 step 都检测（开销大，仅用于精确排查）
bash train.sh
```

#### 方式 C：mmengine monkey-patch（零业务代码修改）

```python
# 在训练启动脚本入口添加
from loss_graph_check import check_loss_graph_consistency
import torch.distributed as dist

LOSS_MODULE_MAP = {
    "loss_cls":  "det_head",
    "loss_reg":  "det_head",
    # ... 按实际构建
}

_original_parse_losses = None

def _patched_parse_losses(self, losses):
    global _original_parse_losses
    # 调用原始 parse_losses
    result = _original_parse_losses(self, losses)
    # 在反向前插入检测
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    check_loss_graph_consistency(
        loss=losses,
        loss_module_map=LOSS_MODULE_MAP,
        rank=rank,
        world_size=world_size,
        iter_count=getattr(self, '_iter_count', 0),
    )
    return result

# 注入 patch
from mmengine.model import BaseDDP
_original_parse_losses = BaseDDP.parse_losses
BaseDDP.parse_losses = _patched_parse_losses
```

> 完整模板见 `templates/train_loop_integration.py`

### 4.3 执行前确认清单

```
┌──────────────────────────────────────────────────────────────────────┐
│ Loss 反向图一致性检测 — 执行前确认                                     │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│ [ ] 1. loss_graph_check.py 已复制到工程目录                            │
│ [ ] 2. loss_module_map 已构建（loss_key → module_name）               │
│ [ ] 3. 训练脚本已插入 check_loss_graph_consistency 调用                 │
│ [ ] 4. 插入位置正确（loss 计算后、反向传播前）                           │
│ [ ] 5. 环境变量 NPU_CHECK_GRAPH_CONSISTENCY_STEP 已设置                │
│ [ ] 6. 语法检查通过（python -c "import xxx"）                         │
│                                                                      │
│ 检测方案:                                                             │
│   检测 step: {check_steps}（如 50,100）                                │
│   loss_module_map: {loss_module_map}                                  │
│                                                                      │
│ SSH 连接: {ssh_info}                                                   │
│ 代码路径: {code_path}                                                  │
│ 训练命令: {train_cmd}                                                  │
│                                                                      │
│ 是否继续执行？(y/n)                                                     │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 五、Phase 3：SSH 远程训练检测

### 5.1 训练执行

```bash
# 步骤 1: SSH 连接
ssh {user}@{host} -p {port}

# 步骤 2: 进入代码目录
cd {code_path}

# 步骤 3: 设置环境变量（指定检测 step）
export NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100

# 步骤 4: 启动训练（后台运行）
nohup bash tools/train.sh {config} {npu_count} \
    --work-dir {work_dir} > {work_dir}/train.log 2>&1 &
TRAIN_PID=$!
echo "训练已启动，PID: $TRAIN_PID"

# 步骤 5: 监控训练进度，等待到达检测 step
tail -f {work_dir}/train.log | grep -E "\[STEP\]|BROKEN|CONSISTENCY"

# 步骤 6: 达到检测 step 后（或检测到 BROKEN 输出后），终止训练
# ⚠️ 必须使用健壮进程清理流程（见 §5.3）

# 步骤 7: 取回日志到本地
scp {user}@{host}:{work_dir}/train.log ./logs/train_loss_check.log
```

### 5.2 检测输出格式

当检测到断图时，rank 0 会打印以下格式的诊断表：

```
================================================================================
[iter=50] LOSS BACKWARD GRAPH CONSISTENCY CHECK (BROKEN ONLY)
================================================================================
[loss_map]
rank0: mod=map_head rg=True gf=<MulBackward0 object at 0x...> val=0.12345
rank1: mod=map_head rg=True gf=NONE val=0.00000  !!!!!!BROKEN
rank2: mod=map_head rg=True gf=<MulBackward0 object at 0x...> val=0.23456
rank3: mod=map_head rg=True gf=<MulBackward0 object at 0x...> val=0.34567
------------------------------------------------------------
[loss_lane]
rank0: mod=lane_head rg=True gf=<AddBackward0 object at 0x...> val=0.05678
rank1: Missing Loss, FORWARD_NOT_PRODUCED in loss_lane !!!!!!BROKEN
rank2: mod=lane_head rg=True gf=<AddBackward0 object at 0x...> val=0.06789
rank3: mod=lane_head rg=True gf=<AddBackward0 object at 0x...> val=0.07890
------------------------------------------------------------
BROKEN GRAPH DETECTED! This can cause HCCL timeout during backward pass.
================================================================================
```

**字段说明**:

| 字段 | 含义 | 判定依据 |
|------|------|---------|
| `mod` | loss 归属模块名 | 来自 loss_module_map |
| `rg` | requires_grad | loss tensor 是否需要梯度 |
| `gf` | grad_fn | 反向图节点；`NONE`=无 grad_fn（断图）；`MISSING`=loss_key 不存在（前向未产出） |
| `val` | loss 值或 shape | 标量显示数值，非标量显示 shape |
| `!!!!!!BROKEN` | 断图标记 | 该 rank 的 loss 存在断图问题 |

### 5.3 健壮进程清理流程

> **⚠️ 必须执行**: 训练终止后必须使用健壮清理流程。
> 详见 Skill 01 §3.4「健壮进程清理流程」。

```bash
# 杀死所有相关进程（SIGKILL）
pkill -9 -f "train" 2>/dev/null
pkill -9 -f "torchrun" 2>/dev/null
pkill -9 -f "python.*train" 2>/dev/null

# 等待进程死亡
sleep 5

# 验证进程已死亡
REMAINING=$(pgrep -f "train|torchrun|python.*train" 2>/dev/null | wc -l)
[ "$REMAINING" -gt 0 ] && pgrep -f "train|torchrun|python.*train" | xargs kill -9 2>/dev/null

# 等待端口释放
for i in $(seq 1 10); do
    ss -tlnp 2>/dev/null | grep -q ':29501 ' || { echo "✅ 端口已释放"; break; }
    echo "⏳ 等待端口释放... ($i/10)" && sleep 3
done
```

### 5.4 未检测到 BROKEN 的情况

如果训练日志中没有 BROKEN 输出，说明在该检测 step 各 rank 的 loss 反向图一致。
此时应：

1. **扩大检测范围**: 增加 NPU_CHECK_GRAPH_CONSISTENCY_STEP 的检测点
2. **检查是否卡在检测前**: 如果训练在到达检测 step 前就卡死，断图可能发生在更早的 step
3. **考虑其他根因**: 排查通信配置（HCCL_EXEC_TIMEOUT 等）、网络问题、OOM 等
4. **联合 Skill 06**: 注入 DEBUG 日志定位卡死的具体位置

---

## 六、Phase 4：根因定位

### 6.1 BROKEN 对比表分析

对每个 BROKEN 的 loss_key，逐 rank 分析：

```
分析步骤:

1. 确定断图 loss_key（BROKEN 标记的项）
2. 找出哪些 rank 正常（gf 有值）、哪些 rank 断图（gf=NONE 或 MISSING）
3. 查看 mod 字段确认归属模块
4. 查看 val 字段对比各 rank 的 loss 值

判定:
  - 部分 rank gf=NONE → 反向图断裂（该 rank 的 loss 未产生梯度计算图）
  - 部分 rank MISSING → 前向未产出（该 rank 前向未计算该 loss）
```

### 6.2 根因分类与定位

| 现象 | 根因类型 | 定位方法 | 修复方向 |
|------|---------|---------|---------|
| 部分 rank `gf=NONE`，`val=0.00000` | **条件分支**：某 rank 的 loss 走了 zero 分支 | 检查 loss 计算中的条件判断（`if num_pos > 0`） | 统一各 rank 的分支逻辑，确保所有 rank 走相同路径 |
| 部分 rank `MISSING`（FORWARD_NOT_PRODUCED） | **前向跳过**：某 rank 的前向未产出该 loss | 检查前向计算中是否有条件跳过 head | 确保 head 在所有 rank 上都产出 loss（空时返回 zero loss） |
| 部分 rank `gf=NONE`，`val` 为非零数值 | **detach 或 item**：loss 被 detach 或转标量 | 检查 loss 计算中是否有 `.detach()` / `.item()` | 去除不必要的 detach，保持梯度链 |
| 各 rank `gf` 类型不同（如 `<MulBackward0>` vs `<AddBackward0>`） | **计算路径不同**：各 rank 走了不同的 loss 计算路径 | 检查 loss 计算中的动态分支 | 统一计算路径，消除 rank 间差异 |
| 所有 rank `gf=NONE` | **全局问题**：所有 rank 的该 loss 都无梯度图 | 检查该 loss 是否被全局 detach 或来自非模型输出 | 检查 loss 与模型参数的梯度链是否完整 |

### 6.3 根因定位报告

```markdown
# Loss 反向图断图根因定位报告

## 检测概要
- 检测 step: 50, 100
- 检测到 BROKEN 的 loss_key: loss_map, loss_lane
- 涉及 rank: rank1

## BROKEN 分析

### loss_map（归属模块: map_head）
| rank | grad_fn | val | 状态 |
|------|---------|-----|------|
| rank0 | MulBackward0 | 0.12345 | ✅ 正常 |
| rank1 | NONE | 0.00000 | ❌ 断图 |
| rank2 | MulBackward0 | 0.23456 | ✅ 正常 |
| rank3 | MulBackward0 | 0.34567 | ✅ 正常 |

**判定**: rank1 的 loss_map 为 0 且 grad_fn 为 NONE → rank1 走了 zero loss 分支
**根因**: map_head 中存在条件分支，当 map_targets 为空时返回 zero loss
**定位**: `map_head.py:128` — `if map_targets.numel() == 0: return torch.zeros(1, device=...)`

### loss_lane（归属模块: lane_head）
| rank | grad_fn | val | 状态 |
|------|---------|-----|------|
| rank0 | AddBackward0 | 0.05678 | ✅ 正常 |
| rank1 | MISSING | — | ❌ 前向未产出 |
| rank2 | AddBackward0 | 0.06789 | ✅ 正常 |
| rank3 | AddBackward0 | 0.07890 | ✅ 正常 |

**判定**: rank1 完全缺失 loss_lane → 前向跳过了 lane_head
**根因**: lane_head 在 lane_labels 为空时跳过了整个 head 计算
**定位**: `lane_head.py:45` — `if lane_labels is None: return {}`

## 根因总结
- 直接原因: rank1 的 batch 中 map_targets 和 lane_labels 为空
- 深层原因: 数据采样导致部分 rank 的 batch 缺少特定任务标注
- 影响: loss_map 和 loss_lane 在 rank1 上断图，若独占参数则引发 HCCL 超时
```

---

## 七、Phase 5：修复建议与验证

### 7.1 修复方案

根据根因类型给出修复方案：

| 根因类型 | 修复方案 | 代码示例 |
|---------|---------|---------|
| **条件分支返回 zero** | 确保返回的 zero loss 保持梯度链 | `return torch.zeros(1, device=x.device, requires_grad=True)` → `return (x.sum() * 0).requires_grad_(True)` |
| **前向跳过 head** | 即使无数据也产出 zero loss | `if targets is None: return {}` → `if targets is None: return {"loss_x": pred.sum() * 0}` |
| **detach 断链** | 去除不必要的 detach | `loss = loss.detach()` → 移除 detach |
| **数据采样不均** | 确保各 rank 的 batch 包含相同任务的数据 | 调整 DistributedSampler 或 collate_fn |
| **DDP find_unused_parameters** | 确保配置正确 | `find_unused_parameters=True` 或使用 `static_graph` + `no_sync` |

### 7.2 zero loss 的正确写法

> **关键**: zero loss 必须保持梯度链，否则 grad_fn 为 NONE 仍然断图。

```python
# ❌ 错误写法: grad_fn 为 NONE，仍然断图
if targets.numel() == 0:
    loss = torch.zeros(1, device=device)  # 无梯度链

# ❌ 错误写法: 虽然有值但无梯度链
if targets.numel() == 0:
    loss = torch.tensor(0.0, device=device)

# ✅ 正确写法: 基于模型输出构造 zero loss，保持梯度链
if targets.numel() == 0:
    loss = pred.sum() * 0  # pred 是模型输出，有梯度链

# ✅ 正确写法: 使用模型参数构造 zero loss
if targets.numel() == 0:
    zero_params = sum(p.sum() for p in model.parameters()) * 0
    loss = zero_params
```

### 7.3 验证计划

修复后，重新运行检测验证：

```bash
# 1. 修改代码后，重新启动训练
export NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100
bash train.sh

# 2. 检查训练日志: 确认无 BROKEN 输出
grep "BROKEN" train.log
# 预期: 无输出（修复成功）

# 3. 检查训练是否正常完成（不再卡死）
grep "\[STEP\]" train.log | tail -5
# 预期: step 持续增长，达到目标步数

# 4. （可选）使用 Skill 07 对比修复前后性能
python ${SKILL07_DIR}/scripts/parse_training_log.py \
  <log_before_fix> <log_after_fix> \
  -o compare_fix.xlsx -skip 10 -max 200
```

---

## 八、与其他 Skill 的关系

```
Skill 06「训练DEBUG日志框架」(联合使用)
  └─ 先用本 Skill 定位断图 rank 和 loss_key
  └─ 再用 Skill 06 在该 rank/模块注入 DEBUG 日志，精确定位断图触发条件
  └─ 两者独立，可分别使用

Skill 07「step数据对比工具」(修复后对比)
  └─ 修复断图后，用 Skill 07 对比修复前后的训练日志
  └─ 验证修复是否解决了卡死问题、是否影响性能

Skill 05「低效代码优化」(代码扫描补充)
  └─ 本 Skill 扫描 loss 计算的分支不一致问题
  └─ Skill 05 扫描代码级性能反模式
  └─ 两者扫描维度不同，可并行执行

总控 Skill「训练性能调优」(编排)
  └─ 当 HCCL 超时/训练卡死时，总控 Skill 调度本 Skill 进行断图检测
  └─ 排除断图问题后，再进入性能优化流程
```

---

## 九、所需输入

### 9.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `code_path` | 待检测的源代码目录（本地或远程） | `/home/user/your_project/` |
| `loss_dict` | 训练中的 loss 字典 | `{loss_key: loss_value}` |

### 9.2 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ssh_info` | — | SSH 连接信息（远程训练时需要） |
| `train_cmd` | — | 训练启动命令 |
| `check_iters` | 环境变量 | 指定检测的 step 列表 |
| `loss_module_map` | 自动构建 | {loss_key: module_name} |
| `target_steps` | 检测 step + 少量后续 | 训练目标步数 |

---

## 十、环境变量

| 环境变量 | 说明 | 默认值 |
|---------|------|--------|
| `NPU_CHECK_GRAPH_CONSISTENCY_STEP` | 逗号分隔的检测 step 列表 | 未设置时每个 step 都检测 |

> **建议**: 设置检测 step（如 `50,100`），避免每步 `all_gather_object` 的通信开销。
> 检测 step 应覆盖训练的不同阶段（warmup 后、稳态期）。

---

## 十一、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| loss_module_map | `workdir/configs/loss_module_map.py` | Phase 1 构建的 loss 归属映射 |
| 修改后的训练脚本 | 用户工程 | Phase 2 集成检测工具 |
| 训练日志 | `workdir/logs/train_loss_check.log` | Phase 3 含 BROKEN 诊断输出 |
| 根因定位报告 | `workdir/reports/loss断图根因定位报告.md` | Phase 4 输出 |
| 修复方案 | `workdir/reports/loss断图修复方案.md` | Phase 5 输出 |

---

## 十二、示例交互

### 示例 1：HCCL 超时排查（完整流程）

```
用户: 训练跑到 step 60 左右就卡死，日志报 HCCL timeout，怎么排查？

Agent:
1. [Phase 1] 代码扫描...
   → 分析 loss dict 结构: {loss_cls, loss_reg, loss_map, loss_lane, loss_traj}
   → 构建 loss_module_map:
     loss_cls→det_head, loss_reg→det_head, loss_map→map_head,
     loss_lane→lane_head, loss_traj→plan_model
   → 插入位置: 训练循环 loss 计算后、backward 前

2. [Phase 2] 工具集成...
   → 复制 loss_graph_check.py 到工程目录
   → 插入 check_loss_graph_consistency 调用
   → 设置 NPU_CHECK_GRAPH_CONSISTENCY_STEP=50,100

3. [Phase 3] 远程训练检测...
   → 启动训练，等待到达 step 50
   → 检测到 BROKEN 输出:
     [loss_map] rank1 gf=NONE val=0.00000 !!!!!!BROKEN
     [loss_lane] rank1 MISSING !!!!!!BROKEN
   → 取回日志

4. [Phase 4] 根因定位...
   → rank1 的 loss_map grad_fn=NONE → 走了 zero 分支
   → rank1 的 loss_lane MISSING → 前向跳过 lane_head
   → 根因: rank1 的 batch 中 map_targets 和 lane_labels 为空

5. [Phase 5] 修复建议...
   → map_head: zero loss 改为 pred.sum()*0 保持梯度链
   → lane_head: 即使无数据也产出 zero loss
   → 验证: 重新训练，确认无 BROKEN 输出，训练不再卡死
```

### 示例 2：仅代码扫描（未出现卡死但怀疑分支不一致）

```
用户: 帮我检查下训练代码里各 rank 的 loss 计算有没有不一致的风险

Agent:
1. [Phase 1] 代码扫描...
   → 分析 loss dict: {loss_cls, loss_reg, loss_map, loss_lane}
   → 发现 map_head.py 中有条件分支:
     if map_targets.numel() == 0: return torch.zeros(1)  ← 零梯度链！
   → 发现 lane_head.py 中有前向跳过:
     if lane_labels is None: return {}  ← 前向未产出！
   → 风险评估: 高风险（数据采样不均时可能触发断图）

2. 生成风险报告:
   → loss_map: 条件分支返回无梯度 zero → 断图风险
   → loss_lane: 前向跳过 → FORWARD_NOT_PRODUCED 风险
   → 建议: 即使不卡死也建议修复（业务逻辑不严谨）
```

### 示例 3：未检测到 BROKEN

```
用户: 训练卡死但不确定是不是断图

Agent:
1. [Phase 1-2] 集成检测工具
2. [Phase 3] 训练到 step 50, 100...
   → 日志无 BROKEN 输出
3. [Phase 4] 分析...
   → 未发现断图，各 rank loss 反向图一致
   → 建议扩大检测范围: NPU_CHECK_GRAPH_CONSISTENCY_STEP=1,5,10,20,30
4. 扩大检测后仍无 BROKEN:
   → 排除断图问题
   → 建议联合 Skill 06 注入 DEBUG 日志定位卡死位置
   → 建议排查 HCCL_EXEC_TIMEOUT 配置、网络连通性、OOM 等
```

---

## 十三、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 核心工具 | `tools/loss_graph_check.py` | ✅ 已有 | Phase 2 工具集成时 |
| 断图诊断方法论 | `reference/loss-graph-breakage-diagnosis-summary.md` | ✅ 已有 | Phase 4 根因定位时 |
| 训练循环集成模板 | `templates/train_loop_integration.py` | ✅ 已有 | Phase 2 代码修改时 |
| loss_module_map 构建模板 | `templates/loss_module_map_builder.py` | ✅ 已有 | Phase 1 loss 结构分析时 |
| **Skill 06** | `skill/06-training-debug-log-framework/` | ✅ 已有 | 联合诊断时 |
| **Skill 07** | `skill/07-step-data-comparison-tool/` | ✅ 已有 | 修复后性能对比时 |

---

## 十四、注意事项

- **检测开销**: `check_loss_graph_consistency` 使用 `dist.all_gather_object` 聚合各 rank 信息，
  每次检测有一次集合通信开销。建议通过 `NPU_CHECK_GRAPH_CONSISTENCY_STEP` 限定检测 step。
- **插入时序**: 必须在 loss 计算完成后、反向传播前调用。此时各 rank 的 `grad_fn` 已生成。
- **BROKEN ≠ 卡死**: 检测到 BROKEN 不必然导致训练卡死（取决于 loss 是否独占参数），
  但 BROKEN 一定意味着各 rank 分支不一致，属于业务逻辑问题。
- **zero loss 梯度链**: 修复时返回的 zero loss 必须保持梯度链（`pred.sum() * 0`），
  否则 grad_fn 仍为 NONE，断图未真正修复。
- **分布式环境未初始化**: 当 `dist` 未初始化时，工具回退为仅基于本 rank 信息检测，
  不会报错但无法检测跨 rank 不一致。
- **mmengine parse_losses**: mmengine 的 `parse_losses` 会对 loss dict 做处理，
  建议在 `parse_losses` 调用前（原始 loss dict）或 `parse_losses` 内部插入检测。
- **HCCL 超时配置**: 如果训练因断图卡死，`HCCL_EXEC_TIMEOUT` 控制超时时间，
  可临时调大超时值以获取更多诊断时间，但根本修复是解决断图问题。
