---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "stateful-checkpoint-resume"
description: |
  多任务训练断点续训（Stateful Checkpoint Resume）增强 Skill。面向昇腾 NPU 大规模
  多任务长周期训练（典型场景：21 个强耦合子任务、动态比例混合采样），
  解决传统断点续训"模型参数连续但训练数据序列偏离"的隐蔽一致性问题，
  使恢复后的训练在数学期望上与未中断情况严格等价。

  **核心能力**:
    - StatefulDataLoader 升级：将 DataLoader 升级为有状态数据加载器，
      暴露 state_dict()/load_state_dict() 标准状态接口
    - Checkpoint 集成 dataloader 状态：checkpoint 成为完整训练上下文快照
      （模型参数 + 优化器 + message_hub + 数据读取位置 + 采样规则）
    - 恢复时重构完整训练上下文：load_state_dict 框架恢复 +
      resume(start_iter) 业务层显式迭代对齐双重保证
    - num_workers>0 场景的 Worker 状态处理：逻辑迭代点对齐 + 丢弃预取批次
    - 入口异常捕获：异常场景向平台抛出异常，支撑平台自动拉起
    - 续训一致性验证：恢复前后数据序列 / loss 曲线 / 迭代计数对齐校验

  **适用场景**: 多任务混合采样训练、随机采样训练、长周期训练
  （单一固定顺序数据集的传统续训方案不受此问题影响，可跳过）。

  当用户提出"断点续训"、"断点恢复"、"checkpoint 恢复"、"续训后数据不一致"、
  "恢复后 loss 跳变"、"DataLoader 状态"、"StatefulDataLoader"、
  "续训可复现性"、"stateful-checkpoint-resume"时，使用当前 skill。

  其他 Skill 可基于本 Skill 扩展：
    - 「training-stability-config 长稳配置调优」联合使用：稳定性 Skill
      负责故障后自动拉起，本 Skill 负责拉起后从精确中断点恢复，
      两者组合实现"无感知自愈"
    - 「loss-graph-check 反向图一致性检测」可用于恢复前后训练行为对比

keywords:
  - 断点续训
  - 断点恢复
  - checkpoint恢复
  - 续训
  - 训练恢复
  - StatefulDataLoader
  - DataLoader状态
  - 采样器状态
  - 续训一致性
  - 续训可复现性
  - 恢复后loss跳变
  - 数据序列偏离
  - 混合采样恢复
  - stateful dataloader
  - checkpoint resume
  - resume training
  - sampler state
triggers:
  - 断点续训
  - 断点恢复
  - checkpoint恢复
  - 续训数据不一致
  - 恢复后数据不一致
  - 恢复后loss跳变
  - loss曲线不连续
  - 续训可复现
  - DataLoader状态保存
  - StatefulDataLoader
  - 采样器随机种子丢失
  - 迭代位置恢复
  - 多任务混合采样恢复
  - 训练上下文恢复
  - 异常捕获拉起
  - stateful checkpoint resume
  - checkpoint resume
  - resume training
  - dataloader state
  - sampler state
  - stateful-checkpoint-resume
compatibility:
  frameworks:
    - PyTorch >= 2.0 (torchdata.stateful_dataloader)
    - mmengine / 自定义训练循环均可适配
  hardware:
    - Huawei Ascend NPU / NVIDIA GPU（框架层改造，硬件无关）
  python: ">= 3.8"
  distributed:
    - torch.distributed (DDP) / torch.npu.distributed (HCCL)
metadata:
  category: stability
  depends_on: []
  related_skills:
    - training-stability-config  # 长稳配置调优（联合使用，实现无感知自愈）
    - loss-graph-check  # 恢复前后训练行为对比
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# 多任务训练断点续训增强 — 操作手册

> **适用场景**: 多任务 / 随机采样 / 长周期分布式训练的断点续训增强，
> 保证恢复后训练上下文（模型 + 优化器 + 数据流）完整一致
> **核心能力**: 代码扫描 → StatefulDataLoader 升级 → Checkpoint 集成 →
> 恢复逻辑改造 → 异常捕获 → 一致性验证

> **定位**: 独立的续训增强 Skill。可在任何使用随机采样 / 多任务混合采样
> 的训练工程中直接完成四个修改点的改造与验证。无需依赖其他 Skill
> 即可完整运行。
>
> **核心改造**（四个修改点）:
> 1. `DataLoader` → `StatefulDataLoader` 升级
> 2. Checkpoint 保存时集成 dataloader 状态
> 3. 断点恢复时 `load_state_dict` + `resume(start_iter)` 重构完整训练上下文
> 4. 训练入口新增异常捕获，支撑平台自动拉起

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

### 禁止提前输出结论

**绝对禁止以下行为：**
- ❌ 在未确认采样类型时直接套用模板（固定顺序 SequentialSampler 的
  传统续训不存在本问题，无需改造）
- ❌ 只改 Checkpoint 保存不改恢复逻辑（或反之）就声称"续训已增强"
- ❌ 未做恢复一致性验证（数据序列 / 迭代计数 / loss 对齐）就输出
  "续训一致性达标"
- ❌ 丢弃 `resume(start_iter)` 显式对齐只依赖 `load_state_dict`
  （复杂多任务 batch_sampler 必须双重保证）

**正确做法：**
- ✅ 严格按照 Phase 1 → 2 → 3 → 4 → 5 顺序完成所有阶段
- ✅ Phase 1 先判定问题是否存在（采样类型分析），不存在则明确告知用户
  无需改造并给出依据
- ✅ Phase 3 恢复逻辑必须同时包含 `load_state_dict` 与
  `resume(start_iter)` 两层
- ✅ Phase 4 验证必须包含"恢复点数据序列 = 未中断序列的严格接续"的
  实证（对比样本索引序列），而非仅看"能跑起来"

### Phase 完成检查点

在每个 Phase 完成后，必须确认以下条件全部满足才能进入下一个 Phase：

```markdown
□ Phase 1: 代码扫描与问题判定完成
  - 采样类型已确认（Random/Distributed/自定义 BatchSampler/固定顺序）
  - 是否需要改造已判定（固定顺序 + 单任务 + num_workers=0 可不改）
  - 现有 checkpoint 保存/恢复代码位置已定位
  - 训练入口位置已定位

□ Phase 2: StatefulDataLoader 升级完成
  - DataLoader 已替换为 StatefulDataLoader（或等效状态化实现）
  - state_dict()/load_state_dict() 接口已验证可用
  - 语法检查通过

□ Phase 3: Checkpoint 保存/恢复 + 异常捕获改造完成
  - 保存逻辑: checkpoint 新增 'train_dataloader' 键
  - 恢复逻辑: load_state_dict + resume(start_iter) 双重恢复
  - 向后兼容: 无 'train_dataloader' 键的旧 checkpoint 可正常加载
  - 训练入口 try/except 已加入（OSError exit 1 / 其他异常 exit 2）
  - 异常时打印完整 traceback 并以非零码退出（平台依赖非零退出码拉起）
  - 语法检查通过

□ Phase 4: 恢复一致性验证完成
  - 在 step A 保存 checkpoint → 杀进程 → 从 checkpoint 恢复
  - 恢复后数据序列与"未中断对照组"严格接续（样本索引对比）
  - 迭代计数 / lr 调度 / 验证触发与中断前连续
  - loss 曲线连续无跳变（偏差 <0.1% 量级）
  - 异常捕获验证: 制造异常时日志含 traceback 且退出码非零

□ Phase 5: 报告已生成
  - 四个修改点 diff 摘要 + 验证数据 + 遗留风险
```

**只有所有检查项都满足，才能生成最终续训增强报告。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| Phase | 任务 | 状态 | 完成度 | 关键产出 | 备注 |
|-------|------|------|--------|---------|------|
| Phase 1 | 代码扫描与问题判定 | ❌/⏳/✅ | 0-100% | 采样类型判定 + 改造必要性结论 | — |
| Phase 2 | StatefulDataLoader 升级（修改点一） | ❌/⏳/✅ | 0-100% | 修改后的 dataloader 代码 | — |
| Phase 3 | Checkpoint 改造 + 异常捕获（修改点二/三/四） | ❌/⏳/✅ | 0-100% | 修改后的 save/resume/入口代码 | — |
| Phase 4 | 恢复一致性验证 | ❌/⏳/✅ | 0-100% | 验证数据（序列对比/loss对比） | — |
| Phase 5 | 报告 | ❌/⏳/✅ | 0-100% | 续训增强报告 | — |
```

**规则：**
1. 每完成一个 Phase 后，必须更新状态表
2. 在生成最终报告前，必须检查状态表，确认所有必选 Phase 都已完成
3. 如果有 Phase 未完成，必须继续执行，不能生成最终报告

### 报告生成前置条件

**在生成最终报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Phase 1 已完成 | □ | 改造必要性已判定 |
| Phase 2-3 已完成 | □ | 四个修改点全部落地 |
| Phase 4 已完成 | □ | 恢复一致性有实证数据 |
| 向后兼容已验证 | □ | 旧 checkpoint 可加载 |

**如果任何一项未满足：**
- ❌ **禁止生成最终报告**
- ❌ **禁止输出"续训一致性达标"等结论**
- ✅ **必须回到未完成的 Phase 继续执行**

---

## 一、问题背景与原理

### 1.1 什么是"隐蔽"的续训不一致

断点续训的核心功能：当训练任务从任意中断点恢复时，不仅模型参数恢复到
精确保存状态，更保证整个训练 **"上下文"** 的完全一致性，使恢复后的
训练过程在数学期望上与未中断情况**严格等价**。

传统断点续训机制只关注三个核心状态：

| 状态 | 载体 | 是否保存 |
|------|------|---------|
| 模型参数 | `model.state_dict()` | ✅ |
| 训练元信息 | `message_hub`（学习率、迭代次数等） | ✅ |
| 优化器状态 | `optimizer.state_dict()` | ✅ |

对**单一、确定性数据流**（固定顺序数据集），该方案能保证训练一致性。
但对多任务训练，数据加载环节引入三种复杂性和不确定性：

| 问题 | 机制 | 后果 |
|------|------|------|
| **随机性** | DataLoader 使用 RandomSampler 或基于 DistributedSampler 的随机采样，随机种子状态中断后丢失，恢复时重新初始化 | 后续看到的数据顺序与中断前预设序列不同 |
| **状态性迭代器** | DataLoader 本质是迭代器，中断时内部迭代状态（当前批次索引、worker 预取状态）被销毁 | 恢复时从数据集/分片起点开始，无法精确回到"下一个待处理样本"位置 |
| **多任务数据混合** | N 个子任务数据以动态比例策略混合采样（BatchSampler/自定义 sampler），混合采样器自身状态（各任务采样轮次、权重衰减）是训练逻辑的组成部分 | 采样器状态重置，破坏既定的数据混合分布 |

**后果定性**: 恢复后模型参数和优化器动量是连续的，但用于训练的数据序列
与原本应走的路径发生偏离，损害 Loss 曲线连续性，最终影响模型性能收敛上限
和可复现性。这是一种**"隐蔽"的不一致**——模型参数看似连续，但训练数据
已悄然改变，无法通过对比参数量发现，只能靠数据序列级校验。

### 1.2 解决思路

将 DataLoader 也视为**有状态对象**，将其状态与模型、优化器一同纳入
检查点的生命周期管理：

```
┌────────────────────────────────────────────────────────────────┐
│  完整训练上下文 Checkpoint                                       │
├────────────────────────────────────────────────────────────────┤
│  model.state_dict()        ← 模型参数                           │
│  optimizer.state_dict()    ← 优化器动量/步数                    │
│  message_hub               ← iter 计数/lr/验证触发等元信息        │
│  train_dataloader          ← 【新增】数据读取位置 + 采样器状态     │
│    └─ snapshot.main_snapshot.sampler_iter_yielded               │
│       └─ 已产出批次数（resume 锚点）                             │
└────────────────────────────────────────────────────────────────┘
```

---

## 二、Skill 总体流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│            断点续训增强 — 五阶段流程                                        │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Phase 1: 代码扫描与问题判定                                               │
│    └─ 确认采样类型（Random/Distributed/自定义/固定顺序）                    │
│    └─ 判定是否需要改造（固定顺序单任务可不改）                               │
│    └─ 定位 checkpoint 保存/恢复代码、训练入口                                │
│    └─ 输出: 采样类型判定 + 改造必要性结论 + 代码位置清单                      │
│                              ↓                                           │
│  Phase 2: StatefulDataLoader 升级（修改点一）                              │
│    └─ DataLoader → StatefulDataLoader 替换                                │
│    └─ 自定义 batch_sampler 补充 state_dict/load_state_dict/resume         │
│    └─ 接口冒烟测试                                                          │
│    └─ 输出: 修改后的 dataloader 代码                                       │
│                              ↓                                           │
│  Phase 3: Checkpoint 改造 + 异常捕获（修改点二/三/四）                      │
│    └─ 保存: checkpoint 新增 'train_dataloader' 键（修改点二）               │
│    └─ 恢复: load_state_dict + resume(start_iter) 双重恢复（修改点三）       │
│    └─ 向后兼容: 旧 checkpoint 无该键时正常降级                              │
│    └─ 训练入口 try/except 异常捕获（修改点四）                              │
│    └─ 输出: 修改后的 save/resume/入口代码                                   │
│                              ↓                                           │
│  Phase 4: 恢复一致性验证                                                   │
│    └─ step A 存 ckpt → 杀进程 → 恢复 → 对照组(不中断)                      │
│    └─ 对比: 数据序列接续 / 迭代计数 / lr / loss 曲线                       │
│    └─ 异常捕获验证: 异常时 traceback + 非零退出码                           │
│    └─ 输出: 验证数据与结论                                                 │
│                              ↓                                           │
│  Phase 5: 报告                                                            │
│    └─ 四个修改点 diff 摘要 + 验证数据 + 遗留风险                            │
│    └─ 输出: 续训增强报告                                                   │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 三、Phase 1：代码扫描与问题判定

### 3.1 信息收集

向用户确认：

| 信息项 | 必需 | 说明 |
|--------|------|------|
| 代码路径 | ✅ | 本地或远程工程根目录 |
| 训练框架 | ✅ | mmengine / 自定义循环 |
| 采样方式 | ✅ | 单任务/多任务、随机/固定、num_workers 数量 |
| 子任务数量与混合策略 | ⚠️ | 多任务场景: 任务数、混合比例方式（动态/固定） |
| 现有 checkpoint 机制 | ⚠️ | 保存频率、保存内容、恢复入口 |
| SSH 连接信息 | ⚠️ | 远程验证时需要 |

### 3.2 采样类型扫描

```bash
# 检测 DataLoader / 采样器构造
grep -rn "DataLoader(\|RandomSampler\|DistributedSampler\|BatchSampler\|SequentialSampler" \
    <code_path> --include="*.py" | head -20

# 检测自定义 sampler（多任务混合采样通常在自定义 batch_sampler 中）
grep -rn "class.*Sampler\|def.*sample\|batch_sampler" <code_path> --include="*.py" | head -20

# 检测 checkpoint 保存逻辑
grep -rn "state_dict\|checkpoint\|save_checkpoint\|ckpt" <code_path> --include="*.py" | grep -i "save\|dump" | head -20

# 检测 checkpoint 恢复逻辑
grep -rn "load_state_dict\|resume\|restore" <code_path> --include="*.py" | head -20

# 检测 message_hub / 迭代计数
grep -rn "message_hub\|iter_count\|cur_iter" <code_path> --include="*.py" | head -10

# 检测训练入口
grep -rn "def main\|parse_args" <code_path>/tools/*.py <code_path>/scripts/*.py 2>/dev/null | head -5
```

### 3.3 改造必要性判定

| 采样形态 | 是否需要本 Skill 改造 | 依据 |
|---------|---------------------|------|
| 固定顺序（SequentialSampler）+ 单任务 + `num_workers=0` | ❌ 不需要 | 数据流确定性，传统三状态续训已保证一致 |
| 固定顺序 + `num_workers>0` | ⚠️ 建议 | worker 预取状态丢失，恢复后可能重复/跳过少量 batch |
| 随机采样（Random/Distributed） | ✅ 必须 | 随机种子状态丢失，数据序列必然偏离 |
| 多任务混合采样（自定义 BatchSampler） | ✅ 必须（本 Skill 目标场景） | 混合采样器状态 + 随机性双重问题 |

> **判定输出**: 若为"不需要"，明确告知用户依据并终止流程；
> 否则继续 Phase 2。

### 3.4 代码位置清单

```markdown
# 代码位置清单
- dataloader 构造: <file>:<line>
- 自定义 sampler: <file>:<line>（若有）
- checkpoint 保存: <file>:<line>
- checkpoint 恢复: <file>:<line>
- 训练入口: <file>:<line>
- num_workers: <N>
```

---

## 四、Phase 2：StatefulDataLoader 升级

### 4.1 替换

```python
# 修改前:
data_loader = DataLoader(dataset, batch_size=..., sampler=..., num_workers=...)

# 修改后:
from torchdata.stateful_dataloader import StatefulDataLoader
data_loader = StatefulDataLoader(dataset, batch_size=..., sampler=..., num_workers=...)
```

### 4.2 原理

标准 PyTorch DataLoader 自身不提供获取/设置内部迭代状态的标准接口。
StatefulDataLoader 继承标准 DataLoader，额外暴露两个关键方法：

**`train_dataloader.state_dict()`** — 序列化并返回数据加载器当前状态，包括：

| 状态 | 说明 |
|------|------|
| 采样器状态 | RandomSampler → 当前随机数生成器状态；DistributedSampler → 当前 epoch 和迭代索引；复杂 BatchSampler → 内部全部采样逻辑状态 |
| 批采样器状态 | 使用了 batch_sampler 时，保存其当前状态 |
| 迭代器状态 | 主进程中的迭代进度（下一个批次索引） |
| （可选）Worker 状态 | `num_workers>0` 时需更复杂机制持久化每个 worker 的预取队列和随机状态；当前聚焦 sampler/batch_sampler 层面（Worker 层用 Phase 3 的 resume 锚点策略规避） |

**`train_dataloader.load_state_dict(state_dict)`** — 精确恢复数据加载器
到保存时的内部状态。

### 4.3 自定义 batch_sampler 的状态化要求

多任务混合采样的自定义 batch_sampler 需要配合改造：

```python
# 自定义多任务 batch_sampler 需具备:
class MultiTaskBatchSampler:
    def state_dict(self):
        """返回各子任务采样进度、混合权重、轮次等全部内部状态"""
        return {
            "sampler_iter_yielded": self.iter_yielded,  # 已产出批次数
            "task_counters": dict(self.task_counters),  # 各任务采样计数
            "mix_weights": list(self.mix_weights),      # 当前混合权重
            # ... 其他内部状态
        }

    def load_state_dict(self, state):
        """回填全部内部状态"""
        self.iter_yielded = state["sampler_iter_yielded"]
        self.task_counters = dict(state["task_counters"])
        self.mix_weights = list(state["mix_weights"])

    def resume(self, start_iter):
        """显式迭代对齐: 接收迭代索引, 重新计算并同步所有内部子状态"""
        self.iter_yielded = start_iter
        # 根据 start_iter 重算各任务进度/权重, 确保下一个 batch
        # 正是混合策略下应产生的下一个 batch
```

> **完整模板见** `templates/stateful_dataloader_integration.py`。
> 若自定义 sampler 已有 `resume()` 则直接复用；否则必须新增——
> Phase 3 的显式对齐依赖它。

### 4.4 接口冒烟测试

```python
# 小步验证 state_dict/load_state_dict 可用
import torch, torchdata.stateful_dataloader as sdl

dl = sdl.StatefulDataLoader(list(range(100)), batch_size=10)
it = iter(dl)
next(it); next(it)                       # 迭代 2 个 batch
sd = dl.state_dict()
print(sd["snapshot"]["main_snapshot"]["sampler_iter_yielded"])  # 预期: 2

dl2 = sdl.StatefulDataLoader(list(range(100)), batch_size=10)
dl2.load_state_dict(sd)
print(next(iter(dl2)))                   # 预期: 与 dl 的 next(iter) 相同
```

---

## 五、Phase 3：Checkpoint 保存与恢复改造

### 5.1 修改点二：保存时集成 dataloader 状态

**修改前**: checkpoint 字典仅包含 model / message_hub / optimizer：

```python
checkpoint = {
    'state_dict': model.state_dict(),
    'message_hub': message_hub.state_dict(),
    'optimizer': optimizer.state_dict(),
}
torch.save(checkpoint, ckpt_path)
```

**修改后**: 主动查询 dataloader 是否具备状态化能力，有则存入：

```python
checkpoint = {
    'state_dict': model.state_dict(),
    'message_hub': message_hub.state_dict(),
    'optimizer': optimizer.state_dict(),
    # ★ 新增: dataloader 状态（完整训练上下文）★
    'train_dataloader': train_dataloader.state_dict(),
    'dataset_meta': dataset_meta,   # 数据集元信息（恢复时校验一致性用）
}
torch.save(checkpoint, ckpt_path)
```

> 保存时增加数据集元信息校验（可选但推荐）:
> ```python
> if 'train_dataloader' in old_ckpt and \
>        pickle.dumps(resumed_dataset_meta) != pickle.dumps(dataset_meta):
>     logger.warning(
>         'The dataset metainfo from the resumed checkpoint is '
>         'different from the current training dataset, please '
>         'check the correctness of the checkpoint or the training dataset.'
>     )
> ```

**意义**: 每个 checkpoint 成为**完整训练上下文快照**——不仅保存模型当前
参数状态，同时保存数据当前读取位置及相关采样规则。

### 5.2 修改点三：恢复时重构完整训练上下文

**修改后恢复逻辑**（在现有 model/message_hub/optimizer 恢复基础上新增）：

```python
self.message_hub.load_state_dict(checkpoint['message_hub'])

# ★ 新增: resume dataloader（完整训练上下文重构）★
if 'train_dataloader' in checkpoint:
    # (1) 框架行为: 恢复采样器随机状态、迭代索引等可序列化状态
    self.train_dataloader.load_state_dict(checkpoint["train_dataloader"])
    # (2) 业务层显式对齐: 解析已产出迭代次数, 主动同步 batch_sampler 全部子状态
    start_iter = checkpoint['train_dataloader']['snapshot'] \
                            ['main_snapshot']['sampler_iter_yielded']
    self.train_dataloader.batch_sampler.resume(start_iter)

# resume optimizer（保持原有逻辑）
if 'optimizer' in checkpoint and resume_optimizer:
    self.optim_wrapper = self.build_optim_wrapper(self.optim_wrapper)
    self.optim_wrapper.load_state_dict(checkpoint['optimizer'])
```

**两层恢复的必要性（双重保证）**:

| 层 | 行为 | 作用 |
|----|------|------|
| `load_state_dict` | 框架行为 | 恢复采样器随机状态、迭代索引等可序列化状态 |
| `resume(start_iter)` | 业务逻辑主动对齐 | batch_sampler 维护着 N 个子任务各自的采样进度、权重等复杂状态；`resume` 接收迭代索引后**重新计算并同步其所有内部子状态**，确保恢复后第一个批次正是 N 个任务按既定混合策略应产生的下一个批次——比单纯依赖采样器自身恢复更健壮、更可控 |

**Worker 状态难题的实用策略**（`num_workers>0`）:
完全恢复每个 Python worker 进程内部状态异常困难。实用策略：
恢复时通过 `resume(start_iter)` 将数据加载器的**逻辑迭代点**前移到中断位置，
然后**丢弃重新初始化 workers 时预取的前几个批次**。虽然浪费少量计算，
但保证数据序列绝对正确。`start_iter` 参数是该策略的关键锚点。

```python
# 恢复后丢弃 worker 预取批次（num_workers>0 时, 按 worker 预取深度丢弃）
DROPPED = 0
for batch in self.train_dataloader:
    if DROPPED < DROP_BATCHES:   # DROP_BATCHES 按 worker 预取深度设定（如 2*num_workers 或保守值）
        DROPPED += 1
        continue
    break  # 第一个"有效" batch
```

> **注意**: 若框架/业务侧对"丢弃哪些 batch"有既定策略，以业务策略为准；
> 关键不变量是**训练实际消费的第一个 batch == 中断点下一个 batch**。

**向后兼容**: `if 'train_dataloader' in checkpoint` 条件加载保证
**不包含该键的旧 checkpoint 仍可正常加载**（降级为传统三状态恢复，
并应打印 warning 提示数据序列可能与原计划偏离）。

### 5.3 修改点四：训练入口异常捕获

**修改前**:

```python
args = parse_args(sys.argv)
main(args)
```

**修改后**: 异常场景向平台抛出异常，使平台能及时发现任务异常并重新拉起：

```python
import os
import traceback

try:
    args = parse_args(sys.argv)
    main(args)
except OSError as e:
    print(f">>>OSError Occur:{e}")
    traceback.print_exc()
    os.exit(1)
except Exception as e:
    print(f">>>Exception Occur:{e}")
    traceback.print_exc()
    os.exit(2)
```

**要点**:
- 必须**打印异常对象 + 完整 traceback**（便于平台/人工定位）
- 必须**非零退出码**（平台依赖退出码判定任务失败并触发拉起）
- 针对"训练作业异常场景直接退出（无日志）"的问题，此改造使异常
  可被平台捕获、可被日志追溯

---

## 七、Phase 4：恢复一致性验证

> 验证是本 Skill 的**核心交付**，必须提供实证数据。

### 7.1 验证设计

```
对照组 A（未中断）: 从 step 0 连续训练到 step B (B > A)
实验组 B（中断恢复）: 训练到 step A → 保存 checkpoint → 杀进程
                     → 从 checkpoint 恢复 → 继续训练到 step B

对比项（step A+1 ~ step B 区间）:
  ① 数据序列: 实验组消费的样本索引序列 == 对照组（严格接续）
  ② 迭代计数: message_hub.iter 与 batch 一一对应，无错位
  ③ lr 调度 / 验证触发: 与中断前连续
  ④ loss 曲线: 偏差 <0.1% 量级（案例02 生产验收指标）
  ⑤ 模型参数: 同 step 下两组参数 reldiff 极小（排除非确定性扰动后可为 0）
```

### 7.2 数据序列采集方法

```python
# 在 collate_fn 或训练循环中注入样本索引记录（验证期临时代码）
sample_log = []
for batch in dataloader:
    sample_log.extend(batch['sample_indices'])   # 数据集原始索引
    # ... 正常训练 ...

# 恢复点前后各记录 WINDOW 个 batch 的索引, 导出 jsonl 对比
import json
with open(f'samples_{group}.jsonl', 'w') as f:
    for i, idx in enumerate(sample_log):
        f.write(json.dumps({'batch': i, 'indices': idx}) + '\n')
```

对比脚本（核心判定）：

```python
# 对照组 step A+1..B 的序列 S_A，实验组恢复后对应序列 S_B
assert S_B == S_A, "恢复后数据序列未严格接续！"
# 通过: 恢复后第一个 batch == 中断点下一个 batch（严格接续）
```

### 7.3 验证步骤（远程执行参考）

```bash
# 1. 对照组: 连续训练
bash train.sh --no-interrupt --end-step ${B} > run_A.log 2>&1

# 2. 实验组: 训练到 A, 存 ckpt, 杀掉
bash train.sh --save-at ${A} > run_B1.log 2>&1 &
# ... 等待 step A 的 checkpoint 落盘 ...
pkill -9 -f "train"

# 3. 实验组: 恢复
bash train.sh --resume ${ckpt_path} --end-step ${B} > run_B2.log 2>&1

# 4. 对比
python compare_resume.py samples_A.jsonl samples_B.jsonl --from-step ${A}
# 预期: 序列一致 + loss 偏差 <0.1% + 参数 reldiff 极小
```

### 7.4 验证判定

| 检查项 | 通过标准 |
|--------|---------|
| 数据序列严格接续 | 恢复后序列与对照组逐样本一致 |
| 迭代计数连续 | iter 与 batch 一一对应，loss 记录/验证触发/lr 调度无错位 |
| loss 连续性 | 偏差 <0.1%（案例02 生产验收指标） |
| 旧 checkpoint 兼容 | 无 'train_dataloader' 键的旧 ckpt 可加载并 warning |
| 异常捕获 | kill -9 外制造异常时，日志含 traceback 且退出码非零 |

---

## 八、Phase 5：报告

```markdown
# 断点续训增强报告

## 背景
- 采样类型 / 子任务数 / 混合策略 / num_workers
- 改造必要性判定结论

## 四个修改点摘要
| 修改点 | 文件:行 | 变更摘要 |
|--------|--------|---------|
| 1. StatefulDataLoader 升级 | ... | DataLoader→StatefulDataLoader |
| 2. Checkpoint 集成 dataloader 状态 | ... | 新增 'train_dataloader' 键 |
| 3. 恢复重构完整训练上下文 | ... | load_state_dict + resume(start_iter) |
| 4. 入口异常捕获 | ... | try/except + 非零退出码 |

## 验证数据
- 数据序列接续: ✅/❌（对比结果摘要）
- loss 偏差: X%（<0.1% 达标）
- 迭代计数/lr/验证触发: ✅
- 旧 ckpt 兼容: ✅
- 异常捕获: ✅

## 遗留风险
- num_workers>0 时丢弃预取批次的少量计算开销
- 自定义 batch_sampler 状态覆盖完整性（列出已覆盖状态字段）
- 数据集变更时的 meta 校验告警处理流程
```

---

## 九、与其他 Skill 的关系

```
Skill「training-stability-config 长稳配置调优」(联合使用，强相关)
  └─ 稳定性 Skill: 通信容错 + 作业高可用 + IO 稳定 → 故障后平台自动拉起
  └─ 本 Skill: checkpoint 完整上下文 → 拉起后从精确中断点恢复
  └─ 组合效果（案例01+02 生产验证）:
     恢复时间 8h→30min (MTTR -85%)，续训精度偏差 <0.1%，
     60 天+ 长稳零计划外中断，自动拉起成功率 100%

Skill「loss-graph-check 反向图一致性检测」(恢复行为对比辅助)
  └─ 恢复前后各跑断图检测，确认恢复未引入 rank 分支不一致

总控 Skill「训练稳定性保障」(编排)
  └─ 长稳需求编排: 稳定性配置 → 本 Skill 续训增强 → 联合长稳验证
```

---

## 十、所需输入

### 10.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `code_path` | 训练工程根目录 | `/home/user/your_project/` |
| `sampler_type` | 采样方式（决定改造范围） | "21 任务动态比例混合采样 + DistributedSampler" |
| `num_workers` | DataLoader worker 数 | 8 |

### 10.2 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ssh_info` | — | SSH 连接信息（远程验证时） |
| `ckpt_interval` | 业务默认 | 验证用 checkpoint 保存点 |
| `drop_batches` | `2*num_workers` 量级 | worker 预取丢弃深度（按业务策略） |

---

## 十一、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| 修改后的 dataloader 代码 | 用户工程 | Phase 2 |
| 修改后的 save/resume 逻辑 | 用户工程 | Phase 3 |
| 修改后的训练入口 | 用户工程 | Phase 3.3 |
| 验证对比数据 | `workdir/logs/samples_{A,B}.jsonl` | Phase 4 |
| 续训增强报告 | `workdir/reports/断点续训增强报告.md` | Phase 5 |

---

## 十二、示例交互

### 示例 1：完整流程（21 子任务多任务训练）

```
用户: 我们 21 个子任务的模型训练经常中断，每次恢复后 loss 曲线都跳一下，
      怀疑续训的数据不对，帮我做断点续训增强

Agent:
1. [Phase 1] 代码扫描...
   → 采样类型: 自定义 MultiTaskBatchSampler（动态比例混合）+ RandomSampler
   → 判定: 必须改造（多任务混合采样，本 Skill 目标场景）
   → 定位: dataloader 构造 train.py:88, 保存 engine.py:201,
            恢复 engine.py:230, 入口 tools/train.py:15

2. [Phase 2] StatefulDataLoader 升级...
   → DataLoader → StatefulDataLoader
   → 为 MultiTaskBatchSampler 补充 state_dict/load_state_dict/resume
   → 冒烟测试: sampler_iter_yielded 正确, load_state_dict 恢复一致 ✅

3. [Phase 3] Checkpoint 改造...
   → 保存: 新增 'train_dataloader' + 'dataset_meta'
   → 恢复: load_state_dict + resume(start_iter) 双重保证
   → 向后兼容: 旧 ckpt 无键时 warning 降级 ✅
   → 入口异常捕获: OSError→exit(1) / Exception→exit(2) ✅

4. [Phase 4] 恢复一致性验证 (step 500 中断)...
   → 对照组连续 vs 实验组 500 存 ckpt 杀进程恢复
   → 数据序列: 严格接续 ✅
   → loss 偏差: 0.03% (<0.1%) ✅
   → 迭代计数/lr/验证触发连续 ✅

5. [Phase 5] 报告...
   → 四修改点摘要 + 验证数据
   → 建议: 配合长稳配置 Skill 的 MA_JOB 自动拉起, 形成无感知自愈
```

### 示例 2：判定无需改造

```
用户: 帮我看看我们的训练需不需要做断点续训增强

Agent:
1. [Phase 1] 代码扫描...
   → 采样类型: SequentialSampler 固定顺序, 单任务, num_workers=0
   → 判定: 数据流确定性, 传统三状态续训 (model+optimizer+message_hub)
     已保证恢复一致性, 无需 StatefulDataLoader 改造
2. 结论: 不改造。若后续引入随机采样或多任务混合, 再启用本 Skill。
```

---

## 十三、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| StatefulDataLoader 集成模板 | `templates/stateful_dataloader_integration.py` | ✅ 已有 | Phase 2/3 代码改造时 |
| 恢复一致性对比脚本 | `templates/compare_resume.py` | ✅ 已有 | Phase 4 验证时 |
| 案例02 原始材料 | `reference/case-02-checkpoint-resume.md` | ✅ 已有 | 需要方案依据/细节时 |
| **长稳配置 Skill** | `training-stability-config-tuning/` | ✅ 已有 | 联合方案（自动拉起）讨论时 |

---

## 十四、注意事项

- **隐蔽性是本问题的本质**: 参数/优化器看似连续，数据序列已偏离。
  验证必须做到**样本索引级**对比，"loss 看着差不多"不构成通过证据。
- **双重恢复不可省**: `load_state_dict`（框架）+ `resume(start_iter)`
  （业务）缺一不可。复杂多任务 batch_sampler 的内部子状态（各任务
  进度、权重）只有显式 `resume` 才能完整重算同步。
- **`start_iter` 路径**: `checkpoint['train_dataloader']['snapshot']
  ['main_snapshot']['sampler_iter_yielded']`——不同 torchdata 版本
  snapshot 结构可能微调，集成时以实际 `state_dict()` 输出为准。
- **Worker 状态取舍**: 不追求恢复每个 worker 进程内部状态（异常困难），
  用"逻辑迭代点对齐 + 丢弃预取批次"换绝对正确性，代价是少量计算浪费。
  丢弃深度按 worker 预取策略设定，宁多勿少。
- **向后兼容**: 条件加载 `if 'train_dataloader' in checkpoint` 必须保留，
  否则存量 checkpoint 全部失效。
- **数据集变更防护**: 恢复时对比 dataset_meta，数据集与 checkpoint
  不一致时必须告警（样本索引映射已变化，强行恢复会产生错误数据）。
- **异常捕获退出码约定**: 平台拉起依赖非零退出码；OSError 与一般异常
  分开退出码便于平台区分 IO 类故障与其他故障（可按平台约定调整）。
- **验证基线**: 生产验收参考案例02——续训精度与中断前偏差 <0.1%，
  恢复时间 30 分钟内（与自动拉起机制联合达成）。
