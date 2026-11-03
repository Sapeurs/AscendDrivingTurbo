# resume_guard

面向 Megatron 风格训练的无损断点续训审计与校验工具

## 概述

`resume_guard` 用于回答一个训练平台最容易被忽略的问题：**这次续训到底是不是无损的？**

「能 load 权重」不等于「无损」。一次完整续训必须恢复五类状态：

| # | 状态类 | 内容 |
|---|--------|------|
| 1 | 模型权重 | 参数、buffer、dtype |
| 2 | 优化器 | m/v、fp32 master、分片元数据、step |
| 3 | 调度与标量 | LR scheduler、iteration、consumed_train_samples、grad-accum 位置、AMP scaler |
| 4 | 随机性 | python / numpy / torch / cuda RNG、RNG tracker、DataLoader per-worker seed |
| 5 | 数据位置 | cycle/epoch、worker offset、seed_offset、拓扑 |

任一类未恢复（尤其是优化器和 worker RNG）都会造成「静默失效」：训练能继续，loss 曲线也正常，但结果已经不可复现。`resume_guard` 通过**统一状态清单（manifest）+ 能力探测 + 重放校验**，把这种静默失效变成可判定的证据，并在无法无损时按策略显式降级或拒绝。

### 工具定位：检测、指导与守门，不替代训练框架的 resume

`resume_guard` **不执行训练，也不代替 Megatron 的 `load_checkpoint` 或 MMEngine 的 `resume`**，不会向训练进程注入代码。它承担三件事：

1. **检测与守门**：`diagnose`/`audit`/`manifest` 检查现有工程的保存与加载接线是否覆盖五类状态；`format_guard` 判断给定 checkpoint 能否在目标格式/并行拓扑下续训；无法无损时 `policy` 可显式拒绝，而不是让训练静默从零开始。
2. **指导修复**：`patch` 生成最小修复（启动参数对齐、`set -eo pipefail` 守卫、worker RNG 片段）；`manifest` 给出「一次无损续训必须恢复哪些状态」的契约，可直接作为接入实现清单。
3. **证明或证伪**：`verify` 通过 `save → resume → 重放 N 步` 给出 L0/L1/L2 判定，证明「续训确实无损」或定位到缺失的状态类。

因此它既可以用于**上线前评估一个训练栈是否具备无损续训能力**，也可以用于**指导把缺失的接线补齐并回归验证**；真正的 resume 动作仍由训练框架完成。

### 核心特性

- **版本化 manifest**：`ResumeManifest` 记录 identity 指纹、数据位置坐标、内容哈希与五类状态文件清单；JSON 使用 `sort_keys=True`，同一状态字节稳定，并输出 `manifest.sha256` 自校验。
- **五种模式**：`diagnose | audit | manifest | patch | verify`。
- **框架无关核心 + 可插拔适配器**：核心不 import torch / megatron；Megatron、自包含 mini 后端、`custom:<module>:<func>` 钩子通过统一 `Backend` 协议接入。
- **重放校验**：`save → resume → 比对后续 N 步 batch 哈希与 loss`，判定 L0 / L1 / L2，并归因到数据位置、优化器状态或非确定性 kernel。
- **强制确定性**：verify 阶段无论 YAML 如何配置，都自动开启 deterministic、关闭 TF32、关闭 cudnn benchmark。
- **显式降级/拒绝**：identity/哈希不一致时绝不静默继续；`policy.on_mismatch` 三态：`refuse | degrade | warn`。
- **显存自适应**：verify 前估算显存，超出可用余量自动 CPU fallback，并在报告中显式标注。
- **离线可复现**：核心、audit、manifest、格式判据与 mini E2E 全部 CPU-only，不联网、不加载大模型。

### 无损分级（刚性判据）

| 级别 | batch 哈希 | loss 判据 | 附加要求 |
|------|-----------|-----------|----------|
| **L0 逻辑无损** | 后续全部 N 步严格相等 | 每步 `abs(loss_b-loss_a)/abs(loss_a+1e-12) < 0.001` | 全部步骤满足 |
| **L1 数值近似** | 不要求 | `abs(loss_b-loss_a) <= atol + rtol*abs(loss_a)`，`rtol=1e-3, atol=1e-4` | 归因非确定性算子 / CUDNN / TF32 |
| **L2 bit 级无损** | 严格相等 | 逐位相等（`struct.pack("<d")`） | 确定性模式、同硬件、同 CUDA 版本 |

判定不得放宽：只要优化器 / LR / worker RNG 任一未恢复，就不能判定 L0。

## 快速开始

### 安装

```bash
cd tools/resume_guard
pip install -e .            # 建议使用较新的 pip；旧版构建隔离可能产出空 wheel
# 零安装运行：
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH:-}"
```

安装后可用 `resume-guard` 控制台命令，或等价地 `python -m resume_guard`。

核心只依赖标准库 + PyYAML；torch 仅在运行 mini 后端时需要。

### 三步上手

```bash
python -m resume_guard --config examples/mini.yaml --mode diagnose
python -m resume_guard --config examples/mini.yaml --mode manifest
python -m resume_guard --config examples/mini.yaml --mode verify --steps 20
```

`examples/mini.yaml` 使用自包含 mini 训练循环（参数 + Adam + Dropout + 确定性采样数据源），无需 Megatron、无需数据集、无需 GPU。

### 一条命令验收

```bash
./examples/run_all.sh
```

脚本依次执行：生成基线 checkpoint → `diagnose` → `manifest` → `verify`（期望 L0）→ 故障注入（删除优化器状态，`diagnose` 必须 refuse）→ 显存不足 fallback 验证。

### 退出码

| 码 | 含义 |
|----|------|
| 0 | OK，判定通过 |
| 1 | warn（有不致命问题） |
| 2 | degrade（显式降级） |
| 3 | refuse（拒绝续训 / 判定不达标） |
| 4 | runtime / IO / 配置 / 内部异常 |

## 架构

```text
                    ┌──────────────────────────────┐
                    │            CLI               │
                    │ diagnose audit manifest      │
                    │ patch verify                 │
                    └──────────────┬───────────────┘
                                   │
   ┌───────────────────────────────┼────────────────────────────────┐
   │                               │                                │
   ▼                               ▼                                ▼
┌─────────────┐              ┌─────────────┐                 ┌─────────────┐
│  manifest   │              │   verify    │                 │ audit /     │
│  identity   │              │  policy     │                 │ diagnose /  │
│  report     │              │  report     │                 │ patch       │
└──────┬──────┘              └──────┬──────┘                 └──────┬──────┘
       │                            │                               │
       └────────────┬───────────────┴───────────────┬───────────────┘
                    ▼                               ▼
            ┌───────────────┐               ┌───────────────┐
            │ format_guard  │               │  adapters     │
            │ 分片/格式/身份 │               │ Backend       │
            └───────────────┘               │ DataPosition  │
                                            │ RNGProvider   │
                                            └───────┬───────┘
                                    ┌───────────────┼───────────────┐
                                    ▼               ▼               ▼
                              backend_mini   backend_megatron   custom hook
```

| 模块 | 职责 |
|------|------|
| `config.py` | YAML → dataclass，默认值、枚举与拓扑校验 |
| `identity.py` | 身份指纹（seed/topology/batch/data_version），不匹配分级 |
| `manifest.py` | 版本化状态清单、内容哈希、`manifest.sha256`、文件完整性 |
| `policy.py` | `refuse/degrade/warn` 三态与 target_level 判定、退出码 |
| `verify.py` | 重放比对 → L0/L1/L2 + 归因 + 报告归档 |
| `format_guard.py` | `torch_dist/legacy` 识别、`sharding_type`、分片完整性、`async_save` |
| `audit.py` | 6 大类 × 五档状态 |
| `diagnose.py` | 五类状态 OK/FAIL + 证据 + 建议 |
| `patch.py` | 最小修复：launch flags / bash 守卫 / YAML；源码补丁需显式开启 |
| `platform_profile.py` | 平台探测、显存预算、CPU fallback、确定性开关 |
| `rng.py` | RNG 状态编解码、worker seed 推导、差异比较 |
| `adapters/` | `Backend` / `DataPosition` / `RNGProvider` 三协议 + 内置实现 |

## 配置

全部字段都有默认值，可只写需要覆盖的部分：

```yaml
run:
  framework: megatron        # megatron | mini | custom:<module>:<func>
  ckpt_dir: /abs/ckpt
  save_interval: 20
  ckpt_format: torch_dist    # torch_dist | legacy
  launch_script: ""          # 可选：audit 用于检查 --load/--save/冷启 flag/pipefail
  load_dir: ""
  flags: []                  # 可选：启动参数列表，供 audit/patch 分析

identity:
  seed_offset: 0
  world_size: 1
  tp: 1
  pp: 1
  cp: 1
  dp: 1
  num_workers: 0
  micro_batch_size: 1
  global_batch_size: 1
  accum_steps: 1
  data_version: ""

platform:
  profile: cpu               # gpu | cpu
  rng_backend: cpu           # cuda | cpu
  deterministic: false       # verify 阶段会被强制开启
  offload: false
  vram_estimate_mb: 0        # 0=自动估算；可人为放大以验证 fallback

adapters:
  backend: auto              # auto | megatron | mini | custom:<m>:<f>
  dataposition: auto
  rng: auto

policy:
  on_mismatch: warn          # refuse | degrade | warn
  target_level: L0           # L0 | L1 | L2

verify:
  steps: 200
  report: resume_report.md
```

## 模式说明

### `diagnose`

逐状态类输出 `OK/FAIL/UNKNOWN`，附具体证据（manifest 缺失类别、格式守卫 issue、状态文件路径、backend 加载结果）与修复建议。检查顺序：加载侧 → 数据续接 → 保存侧。

### `audit`

6 大类 × 五档状态（满足 / 部分满足 / 不满足 / 待确认 / 不适用）：

1. 保存内容（五类状态是否齐全）
2. 保存路径（绝对、可写、非 tracker 目录）
3. 重启自动加载（`--load`/`--save` 对齐、冷启 flag、`--finetune`）
4. 分布式写入（分片完整性、`async_save`）
5. 数据续接（manifest 数据位置、dataloader 状态）
6. 兜底（`set -eo pipefail`、`source set_env.sh` 顺序冲突）

`待确认` 永远不等于 `满足`。

### `manifest`

产出 `manifest.json` + `manifest.sha256`。同一状态重复生成字节稳定；`content_hash` 只覆盖状态内容（identity 指纹、数据位置、格式、文件哈希），不覆盖生成时间。

### `patch`

默认只产出配置/参数/守卫脚本：

- `guard.sh`：`set -o pipefail`；`source set_env.sh` 前后显式恢复 `set -e`，避免环境脚本吞掉崩溃；
- `launch_args.diff`：删除 `--no-load-optim/--no-load-rng/--no-save-*/--finetune`，对齐 `--load/--save`；
- `resume_guard.fixes.yaml`：配置修正。

只有显式 `--allow-code-patch` 才会额外产出 worker RNG 的 Python 补丁。

### `verify`

1. 基线训练到 step N，保存 step-N checkpoint；
2. 记录继续 N+1..N+K 的 per-batch 哈希与 loss（A）；
3. 新后端从 step-N checkpoint resume，重放 K 步（B）；
4. 逐步骤比对 → L0/L1/L2；失败时归档 A、B 与全量哈希对照表；
5. 报告包含判定表、归因、export 产物路径、**CPU fallback 标记**与验证边界。

## Megatron 接入

### 同并行度续训

- `--load` 必须与 `--save` 指向同一 checkpoint 目录；
- 清理 `--no-load-optim`、`--no-load-rng`、`--no-save-*`；
- 不要硬编码 `--finetune`（否则 iteration 恒为 0，实际是从零训练）；
- 用 `diagnose` 确认五类状态齐全，再允许续训。

### 跨并行度扩缩容

`format_guard` 读取 `content_metadata.distrib_optim_sharding_type` 与 `.distcp` 判定：

- `legacy torch`：TP/PP/DP 强绑定，换拓扑直接拒绝；
- `dp_reshardable`：不可跨并行度，拒绝；
- `fully_reshardable` + `torch_dist`：可 reshard，但需要先转存，工具标记 warn。

### 三步适配法

**换框架（如 Megatron → 其他训练栈）**

1. 实现 `Backend` 协议：`probe / reset / train_steps / save / load / find_latest / state_files / data_position`；
2. 在 YAML 写 `adapters.backend: custom:my_pkg.my_module:my_factory`（工厂接收 config，返回后端实例）；
3. 无需改核心：`diagnose / manifest / verify` 直接复用。

**换数据源**

1. 实现 `DataPosition` 协议：`save() / load(payload) / rebuild(seed, world_size, num_workers)`；
2. worker 位置与 seed 偏移必须可确定性重建；
3. `adapters.dataposition` 指向实现；`num_workers/world_size` 改变会触发 identity mismatch policy。

**换随机性来源**

1. 实现 `RNGProvider`：`capture() / restore(state)`，返回可 JSON 序列化状态（bytes 用内置 base64 编码）；
2. 至少覆盖 python/numpy/torch；GPU 场景加 cuda 与 RNG tracker；多 worker 场景加 per-worker seed；
3. `adapters.rng` 指向实现。

### Megatron 已知坑与守卫

| # | 坑 | resume_guard 覆盖 |
|---|----|-------------------|
| 1 | `--load` 未对齐 `--save`、冷启 flag 残留 → 从 0 重训 | audit/patch 解析 flags 与启动脚本 |
| 2 | 硬编码 `--finetune` → iteration 恒 0 | audit 不满足 + patch 删除 |
| 3 | 基座 tracker 被拷进 save 目录 → 误判已有 ckpt | format_guard `tracker_only` |
| 4 | 缺 `set -eo pipefail` → 崩溃被吞 | audit 兜底 + patch `guard.sh` |
| 5 | `KeyError: 'step'`（无 Apex/TE + 分布式优化器 + legacy） | diagnose 优化器状态 FAIL + 建议 |
| 6 | grad dtype key 不一致 | 归因到优化器状态未恢复 |
| 7 | 换卡数后 `dp_reshardable` `Missing key` | format_guard topology 兼容检查 |
| 8 | 无身份指纹/内容哈希 → 无法判定真无损 | manifest identity + content_hash |
| 9 | `async_save` 时序错位 | format_guard warn，禁止判定 L0 |
| 10 | 分片缺失 / rank 不全 | format_guard `shard_incomplete` → refuse |

## 验证结果

以下结果由工具自带的离线验收（pytest 套件 + `examples/run_all.sh`）得到；具体数值随模型与步数配置变化。

| 验收项 | 命令 | 结果 |
|--------|------|------|
| 单元测试 | `python -m pytest -q` | **112 passed** |
| mini E2E | `./examples/run_all.sh` | `verify` 判定 **L2**（满足 target L0），退出码 0 |
| 故障注入（优化器） | 删除 `optimizer.pt` → `diagnose` | `optimizer FAIL`，退出码 **3 refuse** |
| 故障注入（worker RNG） | `tests/test_verify.py` mock backend | 判定低于 L0，归因 worker RNG |
| 故障注入（数据位置） | `tests/test_verify.py` mock backend | batch 哈希不一致，归因数据位置 |
| 故障注入（保存侧） | `tests/test_mock_diagnose.py` | `optimizer FAIL`，证据来自 backend load 的 missing_categories |
| policy 三态 | identity 不一致 | `refuse/degrade/warn` 分别返回 3/2/1 |
| 显存 fallback | `vram_estimate_mb: 1000000` | 自动 CPU，报告标注 `CPU fallback: yes` |
| manifest 自校验 | 篡改 `manifest.json` | `manifest.sha256 mismatch` 拒绝加载 |
| 确定性 | 同配置重复 verify | 判定与 loss bits 一致 |

### 仓库真实代码样本（AscendDrivingTurbo）

工具本身不硬编码本仓库路径；通过配置把 `launch_script` 传入即可审计真实启动脚本：

```bash
python -m resume_guard --config examples/ascenddriving_audit.yaml --mode audit
```

对仓库自带启动脚本（`train/e2e/tools/dist_train.sh`，MMEngine 训练栈，非 Megatron 运行时）的审计结果：

| 审计项 | 状态 | 依据 |
|--------|------|------|
| 保存内容 | 满足 | manifest 五类状态齐全（mini 样本 ckpt） |
| 保存路径 | 部分满足 | 配置为相对路径 |
| 重启自动加载 | 待确认 | 启动脚本无 `--load/--save`（MMEngine 使用 `--resume`） |
| 分布式写入 | 满足 | 分片完整、无 async_save |
| 数据续接 | 部分满足 | 有 dataloader 状态文件，但未经 manifest 校验 |
| 兜底 | **不满足** | `dist_train.sh` 缺少 `set -eo pipefail` |

结论：该脚本一旦崩溃可能被吞掉、平台不会重调度，属于真实缺口；`patch` 可直接产出 `guard.sh` 修复片段。这只是**代码样本审计**，不代表 Megatron 运行时验证。

## 验证边界

- **真实 Megatron-LM 端到端尚未执行**：仓库内不含 Megatron 训练栈；Megatron 适配器由**契约测试**覆盖（mock checkpoint 元数据、`probe/save/load/find_latest`、`sharding_type` 解析、分片完整性），不启动真实训练进程。README 不宣称已完成真实 Megatron L0 复跑；在具备 Megatron 运行时的环境按契约接入后，可用同一套 `diagnose → manifest → verify` 流程验证。
- **L2 只在同硬件、同 CUDA、确定性模式下有意义**；跨硬件/跨版本只能声明「可继续但非 bit 级无损」。
- **跨并行度**：`legacy` 与 `dp_reshardable` 判定为不可无损；`torch_dist + fully_reshardable` 需要先 reshard，工具只告警不代做转换。
- **mini E2E 的 L2 是 bit 级一致**：同一硬件、同一软件栈、单进程、确定性模式；它证明「五类状态齐全即可 bit 级复现」，但不外推到异构硬件/多卡。
- **mini 后端**是自包含教学/验收实现，不代表任何具体生产模型；它用于证明「五类状态齐全时 L0 可复现、缺任意一类则不能」。
- `audit` 对启动脚本的检查基于静态文本；动态生成的启动命令需要用户把最终 flags 写入 `run.flags` 或 `launch_script`。
- 本工具不修改训练代码、不自动提交、不联网；`patch` 仅生成 diff，需要用户自行审阅应用。
- **只对可信 checkpoint 运行**：读取 Megatron `common.pt` 等元数据时使用 `torch.load`，恶意 pickle 可执行任意代码；请勿指向来源不明的 checkpoint。
- **安装方式**：若 `pip install .` 产出空 wheel（旧版 pip 的构建隔离问题），请升级 pip，或直接使用上面的 `PYTHONPATH` 方式运行；也可用 `python -m build`/`setuptools.build_meta` 构建 wheel。