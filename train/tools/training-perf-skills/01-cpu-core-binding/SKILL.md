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
│    └─ 启动训练至指定步数（默认 300 步）                                   │
│    └─ 终止训练，取回日志到本地                                          │
│    └─ 输出: 本地训练日志文件                                            │
│                              ↓                                       │
│  Phase 4: 绑核效果评估                                                 │
│    └─ 集成 Skill 07 生成对比 Excel                                     │
│    └─ 提取 step 11~300 平均单步耗时                                     │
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

### 1.3 绑核方案生成

根据权限情况，生成可用的绑核方案列表：

```
┌──────────────────────────────────────────────────────────────────────────┐
│ 有宿主机 root 权限时，建议做验证对比的绑核方案                              │
│ （每 20 核配给 1 个 rank，依次按 enqueue/dequeue:NPU:DL:Python 分配）      │
├──────────────────────────────────────────────────────────────────────────┤
│ 方案 a: 4:4:6:6   (enqueue=4, NPU=4, DL=6, Python=6)                    │
│ 方案 b: 4:4:4:8   (enqueue=4, NPU=4, DL=4, Python=8)                    │
│ 方案 c: 4:4:8:4   (enqueue=4, NPU=4, DL=8, Python=4)                    │
│ 方案 d: 4:4:2:10  (enqueue=4, NPU=4, DL=2, Python=10)                   │
└──────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────┐
│ 无宿主机 root 权限时，建议做验证对比的绑核方案                              │
│ （每 20 核配给 1 个 rank，依次按 预留:NPU:DL:Python 分配）                 │
├──────────────────────────────────────────────────────────────────────────┤
│ 方案 a: 2:4:6:8   (预留=2, NPU=4, DL=6, Python=8)                       │
│ 方案 b: 2:4:4:10  (预留=2, NPU=4, DL=4, Python=10)  ← 推荐默认方案       │
│ 方案 c: 2:4:8:6   (预留=2, NPU=4, DL=8, Python=6)                       │
│ 方案 d: 4:4:6:6   (预留=4, NPU=4, DL=6, Python=6)                       │
└──────────────────────────────────────────────────────────────────────────┘

核心原则:
  - Python 主进程 > DataLoader > NPU 调度
  - Python 主进程是 CPU 资源的主要消费者，应分配最多核心
  - NPU 计算在 NPU 芯片上执行，CPU 侧主要是调度，2~4 核即可
  - DataLoader 核数适中即可，过多挤占 Python 主进程资源
```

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
export DATA_WORKER_CPU_COUNT=4    # DataLoader worker 绑核核心数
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

### 2.3 代码注入（3 个关键文件）

绑核需要修改/覆盖以下 3 个文件：

```
┌──────────────────────────────────────────────────────────────────────────┐
│ 文件 1: worker.py（DataLoader worker 绑核）                               │
│ 注入位置: _worker_loop() 函数内，signal handler 设置后                     │
│ 注入代码:                                                                 │
│   local_rank = int(os.environ.get("LOCAL_RANK", 0))                      │
│   reserved_cpu_count = int(os.environ.get("RESERVED_CPU_COUNT", "2"))    │
│   npu_cpu_count = int(os.environ.get("NPU_CPU_COUNT", "4"))              │
│   data_worker_cpu_count = int(os.environ.get("DATA_WORKER_CPU_COUNT", "4"))│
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
│ 注入位置: _assign_workers() 方法内，构建 worker_args 时                    │
│ 注入代码:                                                                 │
│   reserved_cpu_count = int(os.environ.get("RESERVED_CPU_COUNT", "2"))    │
│   npu_cpu_count = int(os.environ.get("NPU_CPU_COUNT", "4"))              │
│   data_worker_cpu_count = int(os.environ.get("DATA_WORKER_CPU_COUNT", "4"))│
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

# 4. 生成 CPU_AFFINITY_CONF
# ...（见 2.2 节）

# 5. 执行 enqueue/dequeue 绑核（需 root 权限）
if [ "$HAS_ROOT" = "YES" ]; then
    echo "Executing enqueue/dequeue binding..."
    sudo bash ${BIND_CORE_DIR}/bind_wq.sh
fi

# 6. 覆盖框架文件
BIND_CORE_DIR=$ROOT_DIR/qr_npu_plugin/bind_core_opt
TORCH_PATH=$(pip show torch | grep Location | awk '{print $2"/torch"}')
cp -rf $BIND_CORE_DIR/worker.py $TORCH_PATH/utils/data/_utils/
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
| 训练步数 | ⚠️ | 默认 300 步 |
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

# 步骤 6: 达到指定步数后终止训练
# 方法 A: 通过 PID 终止
kill -SIGINT <pid>  # 优雅终止
# 方法 B: 通过 pkill
pkill -f "dist_train"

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

---

## 四、Phase 4：绑核效果评估

### 4.1 集成 Skill 07 生成对比 Excel

> **⚠️ 关键步骤**: 绑核效果评估必须集成 Skill 07「step数据对比工具」。

```
步骤 4.1.1: 调用 Skill 07 生成 Excel
  python ${SKILL_07_DIR}/scripts/parse_training_log.py \
    <log_before> <log_after> \
    -o <output_dir>/bind_compare_{timestamp}.xlsx \
    -skip 10 -max 290

  参数说明:
    -skip 10: 剔除前 10 步预热数据
    -max 290: 统计 step 11~300 的数据（共 290 步）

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

### 5.1 多方案对比流程

```
1. 基于 Phase 1 生成的方案列表，选择 2~4 个方案进行对比
2. 对每个方案执行:
   a. 修改绑核配置（环境变量）
   b. 重新启动训练（Phase 3）
   c. 取回日志
   d. 生成效果对比报告（Phase 4）
3. 汇总所有方案的效果，生成对比表格
4. 推荐最优方案
5. 如有其他发现，给出进一步建议的绑核方案
```

### 5.2 多方案汇总报告

```markdown
# 绑核方案对比汇总报告

> **分析日期**: {date}
> **对比方案数**: {scheme_count}

## 方案效果对比

| 方案 | 预留 | NPU | DL | Python | 平均 step 耗时 | 变化率 | 推荐度 |
|------|------|-----|-----|--------|----------------|--------|--------|
| {scheme_a} | {a_reserved} | {a_npu} | {a_dl} | {a_python} | {a_time:.2f}s | {a_ratio:+.1f}% | {a_score} |
| {scheme_b} | {b_reserved} | {b_npu} | {b_dl} | {b_python} | {b_time:.2f}s | {b_ratio:+.1f}% | {b_score} |
| {scheme_c} | {c_reserved} | {c_npu} | {c_dl} | {c_python} | {c_time:.2f}s | {c_ratio:+.1f}% | {c_score} |
| {scheme_d} | {d_reserved} | {d_npu} | {d_dl} | {d_python} | {d_time:.2f}s | {d_ratio:+.1f}% | {d_score} |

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
| `data_worker_cpu_count` | `4` | DataLoader 绑核核心数 |
| `python_cpu_count` | `10` | Python 绑核核心数 |
| `train_steps` | `300` | 训练步数 |
| `warmup_skip_steps` | `10` | 预热跳过步数 |
| `bind_scheme` | `2:4:4:10` | 默认绑核方案 |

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
- 训练步数: 300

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
