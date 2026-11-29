---
# ============================================================================
# L1 元数据层（Metadata Layer）
# ============================================================================
name: "training-stability-config"
description: |
  大规模分布式训练长稳（long-stability）训练配置调优 Skill。面向昇腾 NPU 大规模
  多任务同步训练（典型场景：21 个强耦合子任务组成的自动驾驶模型训练），
  从 通信库参数调优、作业调度增强、文件操作优化 三个层面进行系统性配置，
  降低通信异常、传输阻塞及节点故障对整体训练任务的影响，
  实现长周期训练零中断与故障自动恢复。

  **核心能力**:
    - HCCL 通信库参数调优：延长建链/执行超时窗口、精细化 Server 间重传、
      RDMA QoS 与拥塞控制对齐，提升大规模同步训练容错性
    - ModelArts 作业调度参数调优：无限重试与熔断解耦、NPU 故障原地恢复
      快速判定与重调度、内核级 TCP 连接队列调优
    - Moxing 文件操作参数调优：分片化读写降低 Checkpoint 落盘 / 数据集
      加载的 IO 压力，避免训练进程假死
    - 配置审计与差距分析：扫描现有环境变量配置，对照推荐值生成差距报告
    - 验证方案：短周期训练验证 + 故障注入/长稳测试 + 自动拉起成功率统计

  **适用平台**: ModelArts 生产平台（MA_ 参数）和自建集群（HCCL_ / MOX_ 参数）
  均适用，按实际部署环境裁剪。

  当用户提出"长稳训练"、"训练稳定性"、"训练频繁中断"、"HCCL 参数调优"、
  "训练回滚率高"、"节点故障恢复"、"作业自动重试"、"MTTR 太长"、
  "training-stability-config"时，使用当前 skill。

  其他 Skill 可基于本 Skill 扩展：
    - 「stateful-checkpoint-resume 断点续训」联合使用：本 Skill 负责让平台
      在故障后自动拉起任务，断点续训 Skill 负责拉起后从精确中断点恢复，
      两者组合实现"无感知自愈"
    - 「loss-graph-check 反向图一致性检测」在长稳验证中可辅助排查
      卡死类异常是否由断图引起

keywords:
  - 长稳训练
  - 训练稳定性
  - 训练稳定性调优
  - 训练频繁中断
  - 训练回滚
  - 训练中断
  - HCCL参数
  - HCCL调优
  - RDMA重传
  - 作业自动重试
  - 节点故障恢复
  - 自动拉起
  - MTTR
  - ModelArts参数
  - Moxing
  - training stability
  - HCCL tuning
  - fault recovery
triggers:
  - 长稳训练
  - 训练稳定性
  - 训练频繁中断
  - 训练回滚率高
  - 训练中断
  - HCCL参数调优
  - HCCL调优
  - RDMA重传
  - RDMA抖动
  - 链路抖动
  - 节点故障恢复
  - 作业自动重试
  - 自动拉起
  - 自动恢复
  - MTTR
  - 恢复时间太长
  - ModelArts作业参数
  - Moxing参数
  - Checkpoint落盘慢
  - training stability
  - long-stability training
  - HCCL tuning
  - fault tolerance
  - fault recovery
  - training-stability-config
compatibility:
  frameworks:
    - PyTorch >= 2.0 (torch.npu)
    - mmengine / 任意昇腾训练框架
  hardware:
    - Huawei Ascend NPU 大规模集群（多机多卡）
  platform:
    - ModelArts（生产级 AI 训练平台，MA_ 参数生效）
    - 自建昇腾集群（HCCL_ / MOX_ 参数通过环境变量注入）
  python: ">= 3.8"
  distributed:
    - torch.npu.distributed (HCCL)
metadata:
  category: stability
  depends_on: []
  related_skills:
    - stateful-checkpoint-resume  # 断点续训（联合使用，实现无感知自愈）
    - loss-graph-check  # 长稳验证中排查卡死类异常
supported_agents:
  claude_code: ".claude/skills/<name>/SKILL.md（原生格式）"
  cursor: ".cursor/rules/<name>.mdc（YAML frontmatter + Markdown）"
  codex: "AGENTS.md（项目根目录，纯 Markdown）"
  cline: ".clinerules/<name>.md（YAML frontmatter + Markdown）"
  regenerate: "python workdir/skill/convert_skills.py"
---

# 大规模分布式训练长稳配置调优 — 操作手册

> **适用场景**: 大规模多任务同步分布式训练（多机多卡、All-Reduce 密集、
> 长周期运行）的稳定性保障：通信容错、作业级高可用、IO 稳定性
> **核心能力**: 环境检测 → 配置审计 → 配置生成与应用 → 验证 → 报告

> **定位**: 独立的基础稳定性 Skill。可在任何昇腾大规模训练工程中
> 直接审计现有配置、生成调优后的环境变量、应用并验证。无需依赖其他 Skill
> 即可完整运行。
>
> **核心工具**: `templates/stability_env.sh` — 三层参数（HCCL / ModelArts /
> Moxing）的推荐配置模板，按部署平台裁剪后 source 或注入训练启动脚本。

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
- ❌ 在未审计现有配置时直接照搬模板声称"已优化"
- ❌ 在未确认部署平台（ModelArts / 自建集群）时给出 MA_ 参数
  （MA_ 参数仅在 ModelArts 平台生效，自建集群上无意义）
- ❌ 未确认网络 QoS 策略就照抄 `HCCL_RDMA_SL` / `HCCL_RDMA_TC` 推荐值
  （SL/TC 必须与网卡 PFC 优先级、物理网络策略一致，照抄会导致性能劣化）
- ❌ 跳过验证阶段直接生成"稳定性达标"报告

**正确做法：**
- ✅ 严格按照 Phase 1 → 2 → 3 → 4 → 5 顺序完成所有阶段
- ✅ Phase 1 必须先确认部署平台，决定哪些参数层生效
- ✅ Phase 2 必须基于现有配置做差距分析，输出缺失/不合规项
- ✅ Phase 3 应用前必须确认 `HCCL_IF_BASE_PORT` 端口未被占用、
  SL/TC 与网络策略对齐
- ✅ Phase 4 验证未完成前，禁止输出"稳定性达标"结论

### Phase 完成检查点

在每个 Phase 完成后，必须确认以下条件全部满足才能进入下一个 Phase：

```markdown
□ Phase 1: 环境与平台检测完成
  - 部署平台已确认（ModelArts / 自建集群 / 混合）
  - 训练框架与分布式初始化方式已确认
  - 集群规模（节点数/卡数/子任务数）已确认
  - 现有稳定性相关环境变量已采集

□ Phase 2: 配置审计完成
  - 三层参数（HCCL/MA/MOX）逐项对比完成
  - 差距报告已生成（缺失项/不合规项/待确认项）
  - SL/TC 等网络相关参数已与用户或网络侧确认

□ Phase 3: 配置生成与应用完成
  - stability_env.sh 已按平台裁剪生成
  - 端口占用检查通过（HCCL_IF_BASE_PORT）
  - 配置已注入训练启动脚本或平台作业配置
  - 语法/加载验证通过（echo 打印生效值核对）

□ Phase 4: 验证完成
  - 短周期训练验证通过（启动正常、通信正常、无伪超时）
  - （如平台支持）故障注入/自动拉起验证已完成
  - 验证日志已取回并分析

□ Phase 5: 报告已生成
  - 配置清单与依据已给出
  - 风险项与后续观察点已说明
```

**只有所有检查项都满足，才能生成最终稳定性报告。**

### 任务状态追踪表

在整个执行过程中，必须维护以下状态表：

```markdown
| Phase | 任务 | 状态 | 完成度 | 关键产出 | 备注 |
|-------|------|------|--------|---------|------|
| Phase 1 | 环境与平台检测 | ❌/⏳/✅ | 0-100% | 平台/规模/现有配置清单 | — |
| Phase 2 | 配置审计 | ❌/⏳/✅ | 0-100% | 差距分析报告 | — |
| Phase 3 | 配置生成与应用 | ❌/⏳/✅ | 0-100% | stability_env.sh + 修改后的启动脚本 | — |
| Phase 4 | 验证 | ❌/⏳/✅ | 0-100% | 验证日志与结论 | — |
| Phase 5 | 报告 | ❌/⏳/✅ | 0-100% | 稳定性配置报告 | — |
```

**规则：**
1. 每完成一个 Phase 后，必须更新状态表
2. 在生成最终报告前，必须检查状态表，确认所有必选 Phase 都已完成
3. 如果有 Phase 未完成，必须继续执行，不能生成最终报告

### 报告生成前置条件

**在生成最终稳定性报告之前，必须确认以下条件全部满足：**

| 检查项 | 状态 | 说明 |
|--------|------|------|
| Phase 1 已完成 | □ | 部署平台与集群规模已确认 |
| Phase 2 已完成 | □ | 差距报告已输出 |
| Phase 3 已完成 | □ | 配置已应用并核对生效 |
| Phase 4 已完成 | □ | 短周期验证通过（故障注入视平台条件） |
| 风险项已说明 | □ | SL/TC 对齐情况、端口占用、观察点 |

**如果任何一项未满足：**
- ❌ **禁止生成最终稳定性报告**
- ❌ **禁止输出"稳定性达标"等结论**
- ✅ **必须回到未完成的 Phase 继续执行**

---

## 一、问题背景与原理

### 1.1 为什么大规模多任务训练需要专门做长稳配置

典型场景：自动驾驶模型训练由 **21 个强耦合子任务**构成，
呈现典型的大规模同步式分布式训练特征：

| 特征 | 说明 | 稳定性风险 |
|------|------|-----------|
| **All-Reduce 密集型通信** | 21 个子任务在每一次迭代中均需完成梯度同步，通信频次高、数据量大 | 对网络带宽与 RDMA 链路质量要求极高，瞬时链路抖动、交换机拥塞都可能引发通信超时 |
| **单点故障全局失效** | 任一子任务发生异常（通信超时、NPU 硬件错误、OOM 等） | 触发全局训练回滚或异常退出 |
| **长稳训练风险** | 长周期运行（目标 60 天以上） | 网络微秒级抖动、偶发硬件瞬断在长时间运行中极易演变为系统性崩溃 |

**基线（未调优时）典型指标**: 训练中断 >1 次/7天，70% 异常无法自动识别
需人工重启，平均恢复时间（MTTR）可达 4~8 小时。

**调优目标**: 多个完整训练周期零计划外中断；异常场景平台自动拉起成功率 100%；
MTTR 从小时级缩短至 30 分钟以内（下降约 85%）。

### 1.2 三层稳定性优化总体思路

```
┌──────────────────────────────────────────────────────────────────┐
│  稳定性优化三层架构                                                │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ① HCCL 通信库层（节点间通信容错）                                  │
│     - 延长建链/执行超时窗口 → 消除大规模集群下的"伪超时"              │
│     - Server 间精细化重传 → 硬件闪断/链路抖动下的通信鲁棒性           │
│     - RDMA QoS 对齐（SL/TC/Retry）→ 减少拥塞丢包                   │
│                                                                  │
│  ② 作业调度层（节点级故障自愈）                                     │
│     - 无限重试 + 熔断解耦 → 偶发硬件故障不导致长任务永久失败          │
│     - NPU 恢复超时快速判定 → 自愈失败快速重调度、隔离故障节点         │
│     - 内核 TCP 队列调优 → 高并发下 SYN Flood/连接队列溢出缓解        │
│                                                                  │
│  ③ 文件操作层（IO 稳定性）                                         │
│     - Checkpoint/数据集读写分片化 → 降低单次 IO 压力，防训练进程假死  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

> **重要**: 三层参数解决"训练不停"，但不解决"停下来之后从哪继续"。
> 断点续训（checkpoint 完整性、DataLoader 状态恢复）由
> **stateful-checkpoint-resume** Skill 负责，两者联合才构成完整的
> 长稳 + 快速恢复能力。

---

## 二、Skill 总体流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│            长稳训练配置调优 — 五阶段流程                                    │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  Phase 1: 环境与平台检测                                                  │
│    └─ 确认部署平台（ModelArts / 自建集群）                                  │
│    └─ 确认框架、分布式方式、集群规模（节点/卡/子任务数）                      │
│    └─ 采集现有稳定性相关环境变量                                            │
│    └─ 输出: 环境信息 + 现有配置清单                                         │
│                              ↓                                           │
│  Phase 2: 配置审计与差距分析                                               │
│    └─ 三层参数（HCCL/MA/MOX）逐项对照推荐值                                 │
│    └─ 标记缺失项 / 不合规项 / 待网络侧确认项                                │
│    └─ 输出: 差距分析报告                                                   │
│                              ↓                                           │
│  Phase 3: 配置生成与应用                                                   │
│    └─ 从 templates/stability_env.sh 按平台裁剪生成配置                      │
│    └─ 检查 HCCL_IF_BASE_PORT 端口占用                                      │
│    └─ 与用户确认 SL/TC 与网络 QoS 策略一致                                  │
│    └─ 注入训练启动脚本 / 平台作业配置，核对生效值                            │
│    └─ 输出: stability_env.sh + 修改后的启动脚本                             │
│                              ↓                                           │
│  Phase 4: 验证                                                            │
│    └─ 短周期训练验证（启动、通信、无伪超时）                                 │
│    └─ （如平台支持）故障注入 / kill 进程验证自动拉起                         │
│    └─ 取回并分析验证日志                                                    │
│    └─ 输出: 验证结论                                                       │
│                              ↓                                           │
│  Phase 5: 报告                                                            │
│    └─ 配置清单 + 依据 + 风险项 + 后续观察点                                 │
│    └─ 输出: 稳定性配置报告                                                 │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 三、Phase 1：环境与平台检测

### 3.1 信息收集

向用户确认：

| 信息项 | 必需 | 说明 |
|--------|------|------|
| 部署平台 | ✅ | ModelArts（MA_ 参数生效）还是自建集群（仅 HCCL_/MOX_ 参数） |
| 集群规模 | ✅ | 节点数、每节点卡数、子任务/任务数（如 21 子任务） |
| 训练框架 | ✅ | mmengine / 自定义 PyTorch 训练循环等 |
| 现有启动脚本 | ✅ | 本地或远程路径，用于审计已有环境变量 |
| 稳定性目标 | ⚠️ | 长稳周期目标（如 60 天）、MTTR 目标 |
| 历史故障记录 | ⚠️ | 过往中断类型（HCCL timeout / OOM / NPU error / IO 假死） |
| SSH 连接信息 | ⚠️ | 远程操作时需要 |

### 3.2 平台与框架检测

```bash
# 检测训练框架
grep -rn "import mmengine\|from mmengine" <code_path> --include="*.py" | head -5

# 检测昇腾分布式初始化（HCCL）
grep -rn "init_process_group.*hccl\|torch.npu.distributed\|HCCL" <code_path> --include="*.py" | head -10

# 检测启动脚本
ls <code_path>/tools/ 2>/dev/null
grep -rn "torchrun\|torch.distributed.launch" <code_path>/tools/ 2>/dev/null | head -5

# 采集现有稳定性相关环境变量
grep -rn "HCCL_\|MA_JOB_\|MA_NPU_\|MA_SYSCTLS\|MOX_FILE" <code_path>/tools/ <code_path>/*.sh 2>/dev/null

# 远程环境: 查看容器内已生效的环境变量
ssh {user}@{host} "env | grep -E 'HCCL_|MA_|MOX_'"
```

### 3.3 输出

```markdown
# 环境信息
- 部署平台: ModelArts / 自建集群
- 框架: mmengine + PyTorch + torch.npu
- 规模: N 节点 × M 卡，K 个子任务
- 稳定性目标: 长稳 X 天，MTTR ≤ Y 分钟
- 现有配置: （列出已采集到的 HCCL_/MA_/MOX_ 变量，无则标"未配置"）
```

---

## 四、Phase 2：配置审计与差距分析

### 4.1 审计基准（推荐值）

以下推荐值来自自动驾驶 21 子任务长稳训练的生产实践（案例01），
按部署平台裁剪使用。

#### ① HCCL 通信库参数

| 环境变量 | 推荐值 | 说明 |
|---------|--------|------|
| `HCCL_ASYNC_ERROR_HANDLING` | `0` | 关闭异步错误处理，避免瞬时错误导致进程被误杀，由上层框架超时策略接管 |
| `HCCL_CONNECT_TIMEOUT` | `7200`（秒） | 延长设备间 socket 建链超时，适应大规模集群初始化慢的问题。**实际超时 = 配置值 + 20 秒** |
| `HCCL_EXEC_TIMEOUT` | `7200`（秒） | 延长通信执行同步等待时间，避免因 Checkpoint 等操作导致不同步退出 |
| `HCCL_IF_BASE_PORT` | `64000` | 指定 Host 网卡起始端口，系统占用后续 32 个端口，**需确保端口未被占用** |
| `HCCL_OP_RETRY_ENABLE` | `L0:0,L1:1,L2:0` | 仅开启 Server 间通信域的重执行特性，提升硬件闪断场景下的通信鲁棒性 |
| `HCCL_RDMA_RETRY_CNT` | `7` | 最大 RDMA 重传次数，提升链路不稳定情况下的传输成功率 |
| `HCCL_RDMA_SL` | `4` | RDMA Service Level，**必须与网卡 PFC 优先级一致**，否则性能劣化（需网络侧确认） |
| `HCCL_RDMA_TC` | `132` | RDMA Traffic Class（ToS），影响 QoS 与 DSCP 设置（需网络侧确认） |
| `HCCL_RDMA_TIMEOUT` | `20` | RDMA 重传超时系数，增强高延迟网络下的稳定性 |

#### ② ModelArts 作业调度参数（仅 ModelArts 平台）

| 环境变量 | 推荐值 | 说明 |
|---------|--------|------|
| `MA_JOB_RETRY_NUM` | `10000` | 允许的最大故障恢复次数，适配长周期训练任务 |
| `MA_JOB_UNCONDITIONAL_UNLIMITED_RETRY` | `TRUE` | 解除"相同报错最多连续 3 次恢复"的限制，提升极端场景下的任务连续性 |
| `MA_NPU_RECOVER_TIMEOUT_SECS` | `10` | 缩短 NPU 故障原地恢复等待时间，超时后直接触发作业重调度并隔离故障节点 |
| `MA_SYSCTLS` | `{"net.core.somaxconn":"65536","net.ipv4.tcp_max_syn_backlog":"65536"}` | 提升容器 TCP 连接处理能力，减少高并发下的连接超时与丢包（防 SYN Flood） |

#### ③ Moxing 文件操作参数

| 环境变量 | 推荐值 | 说明 |
|---------|--------|------|
| `MOX_FILE_CHUNK_SIZE` | `1048576`（1MB） | 控制 Moxing 文件读写分片大小，降低单次 IO 压力，提高大文件传输稳定性；小分片更易与 copy_parallel 等并行接口配合 |

### 4.2 差距分析输出

逐项对比现有配置与推荐值，输出差距报告：

```markdown
# 配置差距报告

| 参数 | 现值 | 推荐值 | 状态 | 处理 |
|------|------|--------|------|------|
| HCCL_ASYNC_ERROR_HANDLING | 未设置 | 0 | ⚠️ 缺失 | 新增 |
| HCCL_CONNECT_TIMEOUT | 未设置 | 7200 | ⚠️ 缺失 | 新增 |
| HCCL_EXEC_TIMEOUT | 未设置 | 7200 | ⚠️ 缺失 | 新增 |
| HCCL_IF_BASE_PORT | 未设置 | 64000 | ⚠️ 缺失 | 新增 + 端口占用检查 |
| HCCL_OP_RETRY_ENABLE | 未设置 | L0:0,L1:1,L2:0 | ⚠️ 缺失 | 新增 |
| HCCL_RDMA_RETRY_CNT | 未设置 | 7 | ⚠️ 缺失 | 新增 |
| HCCL_RDMA_SL | 未设置 | 4 | ❓ 待确认 | 需与网络侧确认 PFC 优先级 |
| HCCL_RDMA_TC | 未设置 | 132 | ❓ 待确认 | 需与网络侧确认 ToS/DSCP 策略 |
| HCCL_RDMA_TIMEOUT | 未设置 | 20 | ⚠️ 缺失 | 新增 |
| MA_JOB_RETRY_NUM | (按平台) | 10000 | ... | ... |
| ... | | | | |
```

状态标记：✅ 合规 / ⚠️ 缺失或不合规（需新增或修改）/ ❓ 待确认（网络侧依赖项）。

---

## 五、Phase 3：配置生成与应用

### 5.1 生成配置模板

从 `templates/stability_env.sh` 出发，按 Phase 1 确认的平台裁剪：

- 自建集群：删除 `MA_*` 段（平台不消费）
- ModelArts：保留全部三层，`MA_*` 通过平台作业配置注入
- 网络侧未确认的 `HCCL_RDMA_SL` / `HCCL_RDMA_TC`：保留推荐值但**显式标注待确认**

### 5.2 应用前确认清单

```
┌──────────────────────────────────────────────────────────────────────┐
│ 长稳配置应用 — 执行前确认                                              │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│ [ ] 1. 部署平台已确认，模板已按平台裁剪                                 │
│ [ ] 2. HCCL_IF_BASE_PORT 起始端口及后续 32 个端口未被占用               │
│        （检查: ss -tlnp | grep 64000，或 ssh 到各节点逐一确认）          │
│ [ ] 3. HCCL_RDMA_SL / HCCL_RDMA_TC 已与网络 QoS 策略对齐               │
│ [ ] 4. 配置已注入训练启动脚本（source stability_env.sh）或平台作业配置   │
│ [ ] 5. 生效值核对通过: env | grep -E 'HCCL_|MA_|MOX_' 输出与预期一致    │
│ [ ] 6. 已告知用户: 断点续训完整性由 stateful-checkpoint-resume Skill   │
│        保证，本 Skill 只解决"自动拉起"，不解决"从哪恢复"                │
│                                                                      │
│ 是否继续执行？(y/n)                                                    │
└──────────────────────────────────────────────────────────────────────┘
```

### 5.3 注入方式

```bash
# 方式 A: 训练启动脚本 source（自建集群，推荐）
# 在 train.sh 开头加入:
source /path/to/stability_env.sh

# 方式 B: 直接 export（临时验证）
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_CONNECT_TIMEOUT=7200
# ... 逐条（见 templates/stability_env.sh）

# 方式 C: ModelArts 平台作业配置
# 在平台作业的"环境变量"配置项中添加 MA_* / HCCL_* / MOX_* 变量
```

### 5.4 生效值核对

```bash
# 在训练容器/节点内核对
env | grep -E 'HCCL_|MA_|MOX_' | sort
# 与 stability_env.sh 中配置逐项比对
```

---

## 六、Phase 4：验证

### 6.1 短周期训练验证（必做）

```bash
# 1. 启动训练（建议先跑一个 epoch 或 N 个 step 的短周期）
nohup bash tools/train.sh {config} {npu_count} \
    --work-dir {work_dir} > {work_dir}/train.log 2>&1 &

# 2. 观察启动阶段: 建链是否正常（大规模集群初始化慢，属正常现象）
grep -iE "HCCL|connect|timeout|error" {work_dir}/train.log | head -30

# 3. 确认无伪超时: step 持续推进
grep "\[STEP\]" {work_dir}/train.log | tail -5

# 4. Checkpoint 阶段观察: 保存 Checkpoint 时各 rank 是否同步完成
grep -iE "checkpoint|save" {work_dir}/train.log
```

**判定标准**:
- ✅ 训练启动成功，建链耗时在可接受范围（大规模集群首次建链较慢属正常）
- ✅ step 持续推进，无 HCCL timeout
- ✅ Checkpoint 保存/加载不引起 rank 间不同步

### 6.2 故障注入 / 自动拉起验证（平台支持时）

```bash
# 场景 1: kill 训练进程 → 观察平台是否自动重新拉起
kill -9 <train_pid>
# 观察平台日志: 是否触发作业重调度 / 原地恢复

# 场景 2: （如可操作）制造 NPU 故障 → 观察 MA_NPU_RECOVER_TIMEOUT_SECS
# 快速判定后重调度、隔离故障节点的行为

# 统计: 拉起成功率 = 自动恢复次数 / 注入故障次数
```

> 若平台不支持主动故障注入，退化为：记录线上真实故障的自动恢复情况
> （恢复次数、MTTR），作为验证数据。

### 6.3 验证输出

```markdown
# 验证结论
- 短周期训练: ✅/❌ （step 推进情况、有无 HCCL timeout）
- Checkpoint 同步: ✅/❌
- 故障自动拉起: ✅/❌/不适用 （拉起成功率、MTTR 实测）
- 异常项与处理: ...
```

---

## 七、Phase 5：报告

```markdown
# 长稳训练配置调优报告

## 环境概要
- 平台 / 规模 / 框架 / 稳定性目标

## 配置清单（已应用）
| 参数 | 取值 | 依据 |
|------|------|------|
| HCCL_... | ... | 案例01 生产验证值 |
...

## 差距分析结果
（缺失项已全部补齐 / 不合规项已修正 / 待确认项列表）

## 验证结果
（短周期 + 故障注入/线上恢复数据）

## 风险项与后续观察点
- HCCL_RDMA_SL/TC 与网络策略对齐状态
- 端口占用变化（其他作业可能抢占 HCCL_IF_BASE_PORT 段）
- 建议长稳期间持续监控: HCCL 重传次数、作业恢复次数、MTTR 趋势
- 断点续训完整性: 需结合 stateful-checkpoint-resume Skill 验证

## 参考效果（案例01/02 生产数据）
- 长稳训练 60 天以上，多个完整训练周期零计划外中断
- 异常测试覆盖 20+ 典型故障场景，平台自动拉起成功率 100%
- 中断恢复时间由最长 8 小时缩短至 30 分钟（MTTR 下降约 85%）
```

---

## 八、与其他 Skill 的关系

```
Skill「stateful-checkpoint-resume 断点续训」(联合使用，强相关)
  └─ 本 Skill: 让平台在故障后能"自动拉起"（通信容错 + 作业高可用 + IO 稳定）
  └─ 断点续训 Skill: 让拉起后能从"精确中断点"恢复（checkpoint 完整上下文）
  └─ 两者组合 = 无感知自愈（目标: MTTR 30 分钟内、续训偏差 <0.1%）
  └─ 两者独立可分别使用

Skill「loss-graph-check 反向图一致性检测」(长稳验证辅助)
  └─ 长稳验证中若出现训练卡死类异常，先用 loss-graph-check 排除断图
  └─ 排除断图后再排查通信/IO/硬件因素

总控 Skill「训练稳定性保障」(编排)
  └─ 当用户提出长稳需求时，总控 Skill 按序调度:
     本 Skill（配置调优）→ 断点续训 Skill（恢复能力）→ 长稳验证
```

---

## 九、所需输入

### 9.1 必须参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `deploy_platform` | 部署平台 | ModelArts / 自建集群 |
| `code_path` | 训练工程根目录（含启动脚本） | `/home/user/your_project/` |
| `cluster_scale` | 集群规模 | "8 节点 × 8 卡，21 子任务" |

### 9.2 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ssh_info` | — | SSH 连接信息（远程操作时需要） |
| `stability_target` | 60 天长稳 | 长稳周期目标 |
| `mttr_target` | 30 分钟 | 平均恢复时间目标 |
| `fault_inject` | 视平台支持 | 是否执行故障注入验证 |

---

## 十、输出产物

| 产物 | 路径 | 说明 |
|------|------|------|
| 稳定性配置模板 | `workdir/configs/stability_env.sh` | Phase 3 按平台裁剪生成 |
| 差距分析报告 | `workdir/reports/配置差距报告.md` | Phase 2 输出 |
| 修改后的启动脚本 | 用户工程 | Phase 3 注入配置 |
| 验证日志 | `workdir/logs/train_stability_verify.log` | Phase 4 |
| 稳定性配置报告 | `workdir/reports/长稳训练配置调优报告.md` | Phase 5 输出 |

---

## 十一、示例交互

### 示例 1：完整流程（ModelArts 平台）

```
用户: 我们的自动驾驶模型在 ModelArts 上训练频繁中断，7 天中断 1 次以上，
      恢复一次要 4 小时，想做长稳优化

Agent:
1. [Phase 1] 环境检测...
   → 平台: ModelArts，8 节点 × 8 卡，21 子任务
   → 框架: mmengine + PyTorch + torch.npu
   → 现有配置: 仅 HCCL_EXEC_TIMEOUT 未设置，其余未配置

2. [Phase 2] 配置审计...
   → 差距: HCCL 层 9 项缺失，MA 层 4 项缺失，MOX 层 1 项缺失
   → 待确认: HCCL_RDMA_SL / HCCL_RDMA_TC 需与网络侧确认

3. [Phase 3] 配置生成与应用...
   → 生成 stability_env.sh（三层全量）
   → 端口检查: 64000-64031 未占用 ✅
   → SL=4/TC=132 与网络侧 PFC/DSCP 策略确认一致 ✅
   → 注入平台作业配置，生效值核对通过

4. [Phase 4] 验证...
   → 短周期训练: step 持续推进，无 HCCL timeout ✅
   → 故障注入: kill 进程后平台 5 分钟内自动拉起 ✅

5. [Phase 5] 报告...
   → 配置清单 + 验证结果 + 观察点
   → 提示: 恢复后的数据一致性需配合断点续训 Skill 验证
```

### 示例 2：仅配置审计（不改配置）

```
用户: 帮我审一下我们训练脚本里的稳定性配置有没有问题

Agent:
1. [Phase 1] 检测: 自建集群，16 节点，mmengine
2. [Phase 2] 审计结果:
   → HCCL_EXEC_TIMEOUT=1800 偏小（Checkpoint 阶段可能不同步退出）→ 建议 7200
   → HCCL_RDMA_SL 未设置 → 走默认值，需确认是否与网卡 PFC 一致
   → MA_* 参数: 自建集群不生效，无需配置
   → 输出差距报告，不修改代码（用户未要求应用）
```

---

## 十二、L3 资源层索引

> 以下资源仅在需要时加载，避免占用上下文窗口。

| 资源 | 路径 | 状态 | 加载时机 |
|------|------|------|---------|
| 稳定性配置模板 | `templates/stability_env.sh` | ✅ 已有 | Phase 3 配置生成时 |
| 案例01 原始材料 | `reference/case-01-stability-config.md` | ✅ 已有 | 需要参数依据/细节时 |
| **断点续训 Skill** | `stateful-checkpoint-resume/` | ✅ 已有 | 联合方案讨论时 |
| **loss-graph-check Skill** | `loss-graph-consistency-check/` | ✅ 已有 | 长稳验证出现卡死时 |

---

## 十三、注意事项

- **MA_ 参数平台限定**: `MA_JOB_*` / `MA_NPU_*` / `MA_SYSCTLS` 仅在 ModelArts
  平台生效（由平台调度层消费），自建集群上配置无意义。
- **SL/TC 必须与网络对齐**: `HCCL_RDMA_SL` 必须与网卡 PFC 优先级一致、
  `HCCL_RDMA_TC` 需与物理网络 QoS/DSCP 策略一致，**照抄推荐值可能导致
  性能劣化**，应用前必须与网络侧确认。
- **HCCL_CONNECT_TIMEOUT 语义**: 实际超时 = 配置值 + 20 秒。
- **HCCL_IF_BASE_PORT 端口段**: 系统占用起始端口后 32 个端口，应用前检查
  该端口段未被其他作业/服务占用，多作业同机部署时需错开。
- **HCCL_ASYNC_ERROR_HANDLING=0 的副作用**: 关闭异步错误处理意味着瞬时错误
  不会立即杀死进程，而是交给超时策略处理——若超时值未同时调大，
  错误暴露会延迟。两个参数需配套使用。
- **本 Skill 不解决恢复完整性**: 配置调优保证"训练能自动拉起"，
  但拉起后从哪个 step、哪份数据继续，取决于 checkpoint 机制的完整性
  （见 stateful-checkpoint-resume Skill）。多任务训练尤其需要两者联合。
- **参数依据**: 推荐值来自 21 子任务自动驾驶模型长稳训练的生产实践
  （案例01），其他规模场景可按相同思路裁剪，但 SL/TC/端口必须本地确认。
