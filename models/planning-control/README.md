# Planning & Control Model（截断扩散 + 锚点 + 规则门禁）

面向 Ascend NPU 的端到端规控模型。**感知特征由上游模块提供**，本目录只负责
「特征适配 → 场景融合 → 截断扩散轨迹生成 → 规则硬否决 + 学习式选择」。

轨迹输出**对齐 nuPlan：8 s 时域 @ 2 Hz，共 16 个点（0.5 s 间隔）**。
模型参考 DiffusionDrive v1（截断扩散 + 语义锚点 + 2 步 DDIM）与 DiffusionDriveV2
（去噪链即策略 + 锚点内 GRPO + 截断优势 + 两阶段选择器）。

| 项 | 内容 |
|---|---|
| 模块 | `models/planning-control/` |
| 定位 | 学习型端到端规控：轨迹生成 + 规则门禁 / 学习式决策 |
| 时域 | 8 s @ 2 Hz（T=16） |
| 默认规模 | **8,865,803（8.87 M）**，fp32 33.8 MB，训练前向 982.1 MFLOPs/样本 |
| 预置大规模 | **100,551,435（100.55 M）**，fp32 383.6 MB，8,965.0 MFLOPs/样本 |
| 目标硬件 | 昇腾 NPU（Atlas 300I/200I），兼容 GPU / CPU 调试 |
| 训练框架 | MMEngine Runner（`train_mmengine.py` + `configs_mmengine/`） |
| 依赖 | `requirements-mmengine.txt`（唯一清单，含 torch） |

---

## 目录

- [1 设计目标与边界](#1-设计目标与边界)
- [2 总体架构](#2-总体架构)
- [3 快速开始](#3-快速开始)
- [4 输入输出契约](#4-输入输出契约)
- [5 场景编码](#5-场景编码)
- [6 截断扩散生成](#6-截断扩散生成)
- [7 轨迹表示与 nuPlan 对齐](#7-轨迹表示与-nuplan-对齐)
- [8 损失函数](#8-损失函数)
- [9 推理与决策](#9-推理与决策)
- [10 reward 打分系统](#10-reward-打分系统)
- [11 策略优化（Stage B，可选）](#11-策略优化stage-b可选)
- [12 训练流程](#12-训练流程)
- [13 性能与部署](#13-性能与部署)
- [14 测试与验证](#14-测试与验证)
- [15 数据](#15-数据)
- [16 与感知模块的接口](#16-与感知模块的接口)
- [17 已知限制与后续工作](#17-已知限制与后续工作)
- [18 附录：配置项全表 / 术语 / 变更记录](#18-附录配置项全表--术语--变更记录)

---

## 1 设计目标与边界

### 1.1 目标

给定上游感知的目标级特征与高精地图，输出一条 8 秒、2 Hz 的自车未来轨迹，同时满足：

1. **合理**——落在数据分布内，人怎么开它就怎么开；
2. **安全**——不碰撞、不越界、不闯红灯；
3. **可解释**——决策依据能逐项打印，供测试与规控工程师复核。

### 1.2 非目标

| 不做的事 | 原因 |
|---|---|
| 训练感知网络（检测 / 分割 / BEV 融合） | 由上游模块提供，本目录只做特征适配 |
| 图像 backbone、voxel sparse conv、BEV query | 同上 |
| 输出控制量（油门 / 刹车 / 转角） | 本模块输出轨迹，控制由下游 MPC 负责 |
| 闭环仿真与闭环状态管理 | 依赖仿真器，单独立项（见 §17） |
| 高精地图构建与更新 | 上游地图模块职责 |

### 1.3 设计决策总览

评审时最常被问"为什么不用 X"。这张表是速查：

| # | 决策 | 备选方案 | 选择理由 | 详见 |
|---|---|---|---|---|
| D1 | **截断扩散**从锚点起步 | 纯高斯扩散 / 直接回归 / 分类选模式 | 比回归能表达多模态；从锚点起 2 步 DDIM 即收敛，比纯高斯扩散的 10~20 步少一个量级 | §6 |
| D2 | 从**语义锚点**出发而非 `N(0,I)` | 纯高斯起点 | 锚点本身在数据流形上，网络只学残差，且保证轨迹物理可行 | §6.2 |
| D3 | 8 条锚点覆盖意图 | 6 条 / 12 条 | 8 s 时域下"加速/减速"必须单列（4 s 内两者终点只差十几米，8 s 能差 30 m 以上） | §6.2 |
| D4 | 轨迹 `(x, y, sinθ, cosθ)`（内部只预测 `(x, y)`） | `(x, y, θ)` | sin/cos 避免 ±π 回绕；内部 2D + 差分反算航向，才能用乘性噪声/offset 参数化 | §4.5、§6 |
| D5 | `traj_scale = 50`，不压到 [-1,1] | 按 80 归一化到 1.0 | 扩散损失对幅度不敏感，改尺度要连带重标定噪声强度，收益为零 | §7.2 |
| D6 | 手写 attention | `F.scaled_dot_product_attention` | 昇腾侧 SDPA 融合算子与 torch 版本强相关，手写行为可控、便于换 AscendC 算子 | §5.2 |
| D7 | 全自注意力融合（61×61） | 分组 / 局部窗口 / 分层 | token 只有 61 个，全连接代价可忽略；分组会切断"自车↔远处车道"的关联 | §5.3 |
| D8 | 规则硬否决做安全兜底 | 纯学习选优 | 碰撞是不可微二值事件，且单车 GT 里碰撞样本≈0，学不出来 | §10 |
| D9 | reward 硬否决给 −100 | 软惩罚 | 安全项必须一票否决，不能靠权重堆 | §10.5 |
| D10 | 训练用 `smooth_l1` 而非 MSE | MSE | 对离群 GT 更鲁棒 | §8.1 |
| D11 | 意图分数 `s_k` 的 BCE 作辅助损失 | 纯重建 | 单 GT 下回归最优解是条件均值，会退化成单模态、压平多模态 | §8.2 |
| D12 | DDIM 步数编译期常量 | 运行时可配置 | 昇腾导出 OM 时 Python 循环会被展开，动态步数导致图爆炸 | §13.3 |
| D13 | 策略优化默认关闭 | 默认开启 | 实测在 mock 数据上无正收益（§11.6），不放进默认路径 | §11.6 |
| D14 | 选择器先规则否决、再学习排序（`veto_then_learned` 为默认） | 纯 reward / 纯 prior | 安全下限由规则保证，优劣由学出来的 fine 分数决定，不依赖人调权重 | §9.3 |

### 1.4 名词约定

| 名词 | 含义 |
|---|---|
| **锚点（anchor）** | 一条预定义的、物理可行的参考轨迹，用作扩散起点先验 |
| **候选（candidate）/ 模式（mode）** | 从某个锚点出发、经截断 DDIM 去噪后得到的一条轨迹；数量 M = 8 |
| **截断扩散** | 完整扩散有 `T_total=20` 步，只从 `T_trunc = ceil(0.2×20) = 4` 开始去噪，前面视为已知噪声段 |
| **硬否决（hard veto）** | 规则层判定候选不可行，直接赋 `hard_violation_score`，不参与排序 |
| **组（group）** | GRPO 中用于计算相对优势的一组样本，本仓库定义为**同一锚点内的 R 条采样** |
| **意图分数 `s_k`** | `score_head` 输出的 8 维分数，表示"该锚点像不像 GT"，参与损失也参与决策 |
| **fine scorer** | `SimpleSelector` 里给候选打细分的头，输出 1 维分数 |

---

## 2 总体架构

### 2.1 数据流

```
上游感知模块（外部，本仓库不包含）
    agents    [B, 32, 4, 10]   动态障碍物：4 帧历史 × 10 维特征
    map_lines [B, 20, 8, 6]    车道中心线/边界：8 个采样点 × 6 维
    navi      [B,  8, 3]       导航路由：8 个采样点 × 3 维
    ego       [B, 11]          自车状态
    bev_feat  [B, 64, 24, 24]  可选，上游已融合的 BEV 特征
                │
                ▼
    ┌────────────────────────────────────────────────────────────┐
    │ SceneInputAdapter                                          │
    │   AgentAdapter  [B,32,4,10] → 逐帧线性 + 时间维 attn → 32   │
    │   MapAdapter    [B,20,8,6]  → 逐点线性 + 点维 attn  → 20    │
    │   NaviAdapter   [B,8,3]     → 线性 + 位置编码（不池化）→ 8   │
    │   EgoAdapter    [B,11]      → MLP                    → 1    │
    │   合计 61 个 token，[B, 61, d_model]                        │
    └────────────────────────────────────────────────────────────┘
                │   mask [B, 61]
                ▼
    ┌────────────────────────────────────────────────────────────┐
    │ ModalityDropout（仅训练）整段屏蔽某一路 token 及其 mask      │
    └────────────────────────────────────────────────────────────┘
                │
                ▼
    ┌────────────────────────────────────────────────────────────┐
    │ SceneFusion  fusion_layers × SelfAttnBlock（默认 4）         │
    │   Pre-LN + MHA(n_heads) + FFN(ratio 4)                     │
    └────────────────────────────────────────────────────────────┘
                │  场景 token [B, 61, d] + pooled [B, d]
        ┌───────┴────────────────────┐
        ▼                            ▼
   TruncDiffusionHead            score_head
   （head_layers × 块：            （Linear d→8，意图分数 s_k）
     waypoint 自注意力 +
     场景交叉注意力 + FFN，
     predict-offset 出 [B*M, T, 2]）
        │
        ▼  截断起点 x_T = √ᾱ_T·a_k + √(1−ᾱ_T)·ε，再 DDIM × 2 步（η=0）
   8 条候选 [B, M=8, T=16, 2]  →  ×traj_scale  → 米制
        │                        →  traj2d_to_4d 补 (sinθ, cosθ)
        ▼
   决策层（§9）：规则硬否决 → SimpleSelector fine 排序（默认 veto_then_learned）
        │
        ▼
   轨迹 [T=16, 4] @ 2 Hz，自车系，米
```

### 2.2 模块职责

参数量为 `tools/count_params.py` 在默认 8.87 M 配置下的实测值：

| 文件 | 职责 | 关键符号 | 参数量 |
|---|---|---|---|
| `models/adapters.py` | 感知特征 → token | `SceneInputAdapter` + 5 个 adapter | 1,661,184（18.7%） |
| `models/attention.py` | 手写 MHA 与 Self/Cross 块 | `MultiheadAttention`、`SelfAttnBlock`、`CrossAttnBlock` | 被复用，不单独计 |
| `models/fusion.py` | 场景 token 融合 + 模态 dropout | `SceneFusion`、`ModalityDropout` | 3,159,552（35.6%） |
| `models/anchor_prior.py` | 语义锚点库 + 可学习残差 | `ANCHOR_SPECS`、`AnchorPrior` | 512 |
| `models/diffusion_head.py` | 截断扩散去噪器（predict-offset） | `TruncDiffusionHead`、`timestep_embedding` | 3,247,874（36.6%，含 `score_head`） |
| `models/solver.py` | 扩散调度 + DDIM | `alpha_bar_schedule`、`ddim_step`、`forward_diffuse` | 0 |
| `models/selector.py` | 两阶段选择器的 fine 头 | `SimpleSelector` | 794,881（9.0%） |
| `models/loss.py` | 重建 / 平滑 / 意图 BCE | `rec_loss`、`smoothness_penalty`、`intent_bce` | 0 |
| `models/policy.py` | 逐步高斯策略 log π | `stepwise_log_prob`、`stepwise_log_prob_ddim` | 0 |
| `models/grpo.py` | 优势估计与策略损失 | `shape_reward`、`truncate_advantage`、`grpo_loss` | 0 |
| `models/rollout.py` | GRPO 采样 rollout（η=1） | `rollout` | 0 |
| `models/planning_model.py` | 组装与四入口 | `PlanningControlModel` | — |
| `core/config.py` | 五个配置 bean + `get_config()`（无内部依赖的叶子） | `Config`、`ModelConfig`、`TrainConfig`、`InferConfig`、`RewardConfig`、`GRPOConfig` | 0 |
| `reward/*` | 规则打分器 | `RewardScorer` + 16 个 `RewardTerm` | 0 |

### 2.3 一次前向的完整调用链

以推理为例（`model.inference(batch, scorer)`，源码见 `models/planning_model.py`）：

```python
# 1) 适配 + 融合：得到场景 token（模态 dropout 在 eval 下自动关闭）
scene, scene_mask = self.encode(batch)          # [B,61,d], [B,61]

# 2) 锚点 + 截断起点：x_T = √ᾱ_T·a_k + √(1−ᾱ_T)·ε，T = T_trunc = 4（v1 Eq3）
x_t = sqrt(ab[T_trunc]) * anchors + sqrt(1 - ab[T_trunc]) * randn_like(anchors)

# 3) 扩张成 M 份（8 个锚点共享同一份场景特征，融合只算一次）
scene_rep = scene.unsqueeze(1).expand(B, M, S, D).reshape(B*M, S, D)

# 4) DDIM 2 步：每步把 (x_t, t, t_prev) 与锚点、场景做交叉注意力，预测 offset
for t, t_prev in zip(ts[:-1], ts[1:]):
    x_prev = ddim_step(x_t, t, t_prev, anchor, scene_rep, mask, head, ab, eta)

# 5) 反归一化到米制，并补 4D 表示
traj_m  = self._denorm(x_prev)                  # [B,M,T,2] 米制
traj4d  = traj2d_to_4d(traj_m)                  # [B,M,T,4] 航向由差分反算

# 6) 决策：规则硬否决 + fine 排序（默认 veto_then_learned）
scores, rejected = self._decide(select, ..., scorer=scorer)
best = scores.argmax(-1)
```

关键点：**第 3 步的扩张发生在融合之后**。8 条候选共享同一份场景 token，融合只算
一次；否则算力要浪费 8 倍（与 PnP 的 `B→B·R` 展平是同一思路）。

---

## 3 快速开始

```bash
# 0) 依赖（两步；numpy 必须 <2、opencv 必须 4.x，别让 pip 自己解依赖）
#    torch：PyPI 上的 2.2.2 是 CUDA 版（约 2.4 GB），纯 CPU 机器走官方 CPU 源更快
pip install --no-deps torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
#    其余包必须带 --no-deps，否则 pip 会装 GUI 版 opencv 抢 cv2 命名空间，
#    并把 numpy 升到 2.x（torch 2.2 按 numpy 1.x ABI 编译，会直接报错）
pip install --no-deps -r requirements-mmengine.txt

# 0.1) 验收：光 import cv2 不够，必须真跑一次运算才知道 ABI 是否匹配
python -c "import numpy as np, torch, cv2, matplotlib, mmengine; img=np.zeros((8,8,3), np.uint8); print(np.__version__, torch.__version__, cv2.__version__, cv2.resize(img,(4,4)).shape); assert int(np.__version__.split('.')[0]) < 2, 'numpy 必须 <2'"

# 1) 冒烟测试（不需要真实数据，也不需要训练）
python smoke_test.py

# 2) 训练前提自检（环境 / 依赖 / 数据 / 权重 / 单步耗时，有 FAIL 就别开训）
python tools/preflight.py -c configs_mmengine/sft_9m_nuplan.py --step

# 2.1) 数据缓存：仓库自带 3,000 窗口 nuPlan 缓存（55.1 MB，见 §15.2），开箱即可训练。
#      要切满全部 45 个 .db（本机实测 4,738 窗口）自己重建：
python data/nuplan/nuplan_dataset.py --num_samples 6000 --per_db 300 --stride 10

# 3) Stage A：截断扩散 IL（默认 8.87 M，自动探测 NPU / GPU / CPU）
python train_mmengine.py configs_mmengine/sft_9m_nuplan.py

# 4) 昇腾多卡
torchrun --nproc_per_node=8 train_mmengine.py configs_mmengine/sft_9m_nuplan.py

# 5) 评估（与训练验证同口径：l2_sel / l2_best / reward / hard）
python tools/eval_mmengine.py configs_mmengine/sft_9m_nuplan.py --checkpoint work_dirs/sft_9m_nuplan/best_plan_l2_sel@8s_epoch_10.pth

# 6) 推理（--show_all 打印 8 条候选）
python inference.py --checkpoint work_dirs/sft_9m_nuplan/best_plan_l2_sel@8s_epoch_10.pth --show_all

# 7) 换一套 reward 权重并检查生效情况
python inference.py --reward-config my_reward.toml --print-reward
```

### 3.1 100M 规模

默认 8.87 M。要 100 M（实测 **100,551,435**）只改配置里的几个键：

```bash
# 参数量、子模块占比、FLOPs、规模扫描表
python tools/count_params.py configs_mmengine/sft_100m_nuplan.py
python tools/count_params.py --sweep                 # 50M~300M 怎么配

# Stage A（batch 在 train_dataloader 下，轮数在 train_cfg 下）
python train_mmengine.py configs_mmengine/sft_100m_nuplan.py --cfg-options train_cfg.max_epochs=30 train_dataloader.batch_size=8

# Stage B（GRPO，需先有 Stage A 权重）
python train_mmengine.py configs_mmengine/grpo_100m_nuplan.py --cfg-options model.init_from=work_dirs/sft_100m_nuplan/epoch_30.pth
```

规模只由配置决定：`d_model / n_heads / ffn_ratio / agent_layers / map_layers /
navi_layers / fusion_layers / head_layers / selector_layers / t_emb_dim`。
两个预置档位的差别：

| 键 | 8.87 M（`sft_9m_nuplan`） | 100.55 M（`sft_100m_nuplan`） |
|---|---|---|
| `d_model` / `n_heads` | 256 / 8（head_dim 32） | 768 / 12（head_dim 64） |
| `fusion_layers` | 4 | 3 |
| `head_layers` | 2 | 4 |
| 注意力块合计 | 11 | 14 |
| 参数量 | 8,865,803 | 100,551,435 |
| fp32 体积 | 33.8 MB | 383.6 MB |
| 训练前向（单样本） | 982.1 MFLOPs | 8,965.0 MFLOPs |

`train_mmengine.py` 还支持 `--work-dir`、`--resume`、`--no-validate`、
`--print-config`，以及用 `--cfg-options` 覆盖任意配置项。

> **规模不是瓶颈，数据才是。** 在 170 个窗口的 nuPlan 缓存上，100 M 配置的效果
> 反而差于 8.87 M——样本量远小于参数量时，大模型只会过拟合。这条结论只说明
> "该数据量下不该上大模型"，**不能**用来否定 100 M 在真实数据规模上的价值。

### 3.2 工程配置

`.vscode/` 已入库，含 7 个 F5 调试配置（自检 / 9M / 100M / 短跑调试 / 冒烟 /
参数账 / GRPO）。解释器路径按机器不同，`settings.json` 里默认注释掉，首次打开
手动选一次即可（`Ctrl+Shift+P` → `Python: Select Interpreter`）。

`launch.json` 里 `cwd` 一律是 `${workspaceFolder}`：配置中的
`cache_path='data/nuplan_samples'` 是相对 cwd 的，换目录跑会找不到数据。

---

## 4 输入输出契约

### 4.1 输入张量

| 字段 | shape | dtype | 必需 | 说明 |
|---|---|---|---|---|
| `agents` | `[B, 32, 4, 10]` | float | 是 | 32 个目标槽位，4 帧历史，每帧 10 维 |
| `map_lines` | `[B, 20, 8, 6]` | float | 是 | 20 条线，每条 8 个采样点，每点 6 维 |
| `navi` | `[B, 8, 3]` | float | 是 | 8 个路由采样点 |
| `ego` | `[B, 11]` | float | 是 | 自车状态 |
| `agent_mask` | `[B, 32]` | bool | 强烈建议 | True=有效 |
| `map_mask` | `[B, 20]` | bool | 强烈建议 | True=有效 |
| `bev_feat` | `[B, 64, 24, 24]` | float | 否 | 仅 `use_bev=True` |
| `gt_traj` | `[B, 16, 4]` | float | 训练必需 | 米制、自车系 |

### 4.2 各模态特征布局

本模块**不对特征语义做任何假设**，全部走 `nn.Linear` 投影。下表是 mock 数据与
推荐的真实数据布局，供上游对齐参考：

**`agents` 最后 10 维**

| idx | 含义 | mock 取值 |
|---|---|---|
| 0, 1 | `x, y`（自车系，米） | 目标中心 |
| 2, 3 | `vx, vy`（米/秒） | 均匀采样 |
| 4 | `yaw`（弧度） | ±0.1 |
| 5, 6 | `length, width`（米） | 4.0~5.0 / 1.8~2.0 |
| 7, 8 | `type_id_0, type_id_1`（类别 one-hot） | 1.0 / 0.0 |
| 9 | 置信度 | 0.85~1.0 |

**`map_lines` 最后 6 维**

| idx | 含义 | mock 取值 |
|---|---|---|
| 0, 1 | `x, y`（米） | 沿 x 等距采样 |
| 2, 3 | 方向 `sinθ, cosθ` | (0.0, 1.0) → 指向 **+x** |
| 4 | `turn_id` / 线类型 | 0 |
| 5 | 限速（米/秒） | 15.0 |

注意方向用的是**角度的 sin/cos**，不是切向向量 `(dx, dy)`——两者数值可以相同，
语义完全不同：(0, 1) 在这里表示"朝向 +x"，若按 (dx,dy) 理解就成了"朝向 +y"。
这个坑在接真实地图时要特别确认。表示方式与轨迹的 `(sinθ, cosθ)` 保持一致。

**`navi` 最后 3 维**：`(x, y, remain_distance)`。

**`ego` 11 维**：当前约定前 4 维为 `(v, a, yaw_rate, steer)`，其余 7 维留给历史状态；
mock 只填了 `[0] = 速度`，其余为 0。**完整布局在接入真实数据时定稿。**

### 4.3 mask 语义

- `True` 表示**有效**位置，与 PyTorch 的 `key_padding_mask` 语义相反，注意别混淆。
- 注意力内部转换为 `padding = (~key_mask)`，加到 logits 上（`NEG_INF = -1e4`）。
- **不用 `-inf`**：整行都被 mask 时 `softmax(-inf)` 会产生 NaN。用 −1e4 时该行
  变成近似均匀分布，数值安全。
- mask 会一路传到 reward：`collision`、`drivable` 对无效元素返回 `BIG = 1e4`。
  这是踩过坑的（见 §10.6.1）。

### 4.4 输出结构

```python
[
  {
    "traj":         Tensor[16, 4],       # 选中的轨迹，米制自车系
    "traj_all":     Tensor[8, 16, 4],    # 全部候选
    "scores":       Tensor[8],           # 各候选得分（含义随决策模式）
    "anchor_probs": Tensor[8],           # 意图分数 s_k 的 softmax
    "selected_by":  str,                 # 实际生效的决策策略
    "rejected":     Tensor[8] | None,    # veto_then_learned 下是否被硬否决
  },
  ...
]
```

### 4.5 坐标系、归一化与角度

| 项 | 约定 |
|---|---|
| 坐标系 | 自车系，x 向前、y 向左、原点在后轴中心 |
| 单位 | 米、米/秒、弧度（角度仅在打印时用度） |
| 轨迹归一化 | `x, y` 除以 `traj_scale = 50.0` |
| 角度表示 | `(sinθ, cosθ)`，**不归一化**，由 2D 轨迹差分反算 |
| 训练标签 | 米制，归一化在模型内部完成（`_norm` / `_denorm`） |

归一化只作用于位置两维，`sin/cos` 本来就是有界的。这样 `traj_scale` 只影响位置项，
调尺度时角度项的损失不变。

---

## 5 场景编码

### 5.1 适配器

设计前提：**感知特征由上游提供**，本模块不重复造轮子。每个 adapter 只做
"维度对齐 + 时序/序列压缩 → token"。

| Adapter | 结构 | 输入 | 输出 |
|---|---|---|---|
| `AgentAdapter` | `Linear(10, d)` + 时间位置编码 + `agent_layers` × `SelfAttnBlock`（在 `B*N` 维上跑 4 帧）+ 时间维 mean + `LayerNorm` | `[B,32,4,10]` | `[B,32,d]` |
| `MapAdapter` | `Linear(6, d)` + 点位置编码 + `map_layers` × `SelfAttnBlock`（在 `B*L` 维上跑 8 点）+ 点维 mean + `LayerNorm` | `[B,20,8,6]` | `[B,20,d]` |
| `NaviAdapter` | `Linear(3, d)` + 位置编码 + `navi_layers` × `SelfAttnBlock` + `LayerNorm`（**不池化**） | `[B,8,3]` | `[B,8,d]` |
| `EgoAdapter` | `Linear(11,d) → GELU → Linear(d,d) → LayerNorm` | `[B,11]` | `[B,1,d]` |
| `BevAdapter` | `Conv2d(64,d,1)` + 自适应池化到 24×24 + 位置编码 + `LayerNorm` | `[B,64,24,24]` | `[B,576,d]` |

**为什么 Navi 不池化**：路由的终点位置对 `route` / `progress` / `heading` 分项很关键，
池化会把"终点在哪"抹平。8 个点也不多，保留序列成本可以接受。

`d=256` 时 `AgentAdapter` 与 `MapAdapter` 各约 79 万参数，是"薄适配"定位下偏高的一块
（占全模型 18.7%）。若今后要压缩，把 adapter 里的 `SelfAttnBlock` 换成单层 MLP 可省
约 60 万参数，代价是时间维/点维建模能力下降——当前没做，因为 8.87 M 远低于部署预算。

### 5.2 Attention 实现

```python
q = q_proj(x).reshape(B, Nq, h, hd).transpose(1, 2)      # [B, h, Nq, hd]
k = k_proj(kv).reshape(B, Nk, h, hd).transpose(1, 2)     # [B, h, Nk, hd]
v = v_proj(kv).reshape(B, Nk, h, hd).transpose(1, 2)

attn = matmul(q, k.transpose(-1, -2)) * hd ** -0.5       # [B, h, Nq, Nk]
attn = attn + (~key_mask) * (-1e4)                       # True=有效
attn = attn.softmax(-1)
out  = matmul(attn, v)                                   # [B, h, Nq, hd]
return out_proj(out.transpose(1, 2).reshape(B, Nq, d))
```

不使用 `F.scaled_dot_product_attention` 的三个理由：

1. 昇腾侧 `torch_npu` 对 SDPA 的融合算子在部分版本上行为不一致，手写版本可控；
2. 便于后续替换成 `ops/kernels` 里的融合算子或 FlashAttention 变体；
3. 显式暴露 mask 语义，避免不同实现对 `attn_mask` / `key_padding_mask` 的解释差异。

Shape 走查（融合层，d=256）：`[B,61,256]` → q/k/v 各 `[B,8,61,32]` → attn
`[B,8,61,61]` = 每样本 8×3721 = **29,768** 个注意力权重，可以忽略不计。

### 5.3 融合

`SceneFusion` = `fusion_layers` × `SelfAttnBlock` + 末尾一个 `LayerNorm`，Pre-LN 结构：

```
for blk in blocks:  x = x + MHA(LN(x), mask) ; x = x + FFN(LN(x))
x = LayerNorm(x)
```

选全自注意力而不是分组/局部窗口，因为 token 只有 61 个：连接矩阵 `61² = 3721`，
全连接的计算量在整网里占比很小，而分组会切断"自车 token ↔ 远处车道 token"这类
跨模态长程关联——恰恰是规划最需要的。

实测融合层占 **35.6%** 参数（3,159,552），是第二大模块。

### 5.4 模态 dropout

```python
def forward(self, mask, segments, training):
    if not training or self.p <= 0:
        return mask
    out = mask.clone()
    for name, (start, end) in segments.items():
        if name == "ego":
            continue                                  # ego 永不丢弃
        drop = torch.rand(out.shape[0]) < self.p      # 逐样本决定
        if drop.any():
            out[drop, start:end] = False
    return out
```

四个设计点：

1. **屏蔽的是 mask，不是 token。** token 置零后仍会通过残差流进来；把 mask 置
   False 才能让注意力真正忽略它。
2. **只跳过 ego，其余全丢**（含可选的 bev）。没有自车状态的规划无意义；
   而地图/目标/路由任一路失效都应该能降级。
3. **整段丢而不是逐 token 丢。** 逐 token 丢等于给模型加噪声增强，
   整段丢才是模拟"激光失效 / 地图过期"。
4. **逐样本独立决定**，不是整批一起丢——否则一个 batch 里所有样本的模态失效模式
   相同，等于只做了数据量减半。

训练时 `p = modality_dropout_p = 0.1`，推理时由 `self.training` 自动关闭。

---

## 6 截断扩散生成

### 6.1 为什么是"截断"扩散

完整扩散从纯噪声 `t=T_total=20` 走到 `t=0`。本模型把前段直接跳过：

```
完整链:  x_20 → x_19 → … → x_4 → x_3 → x_2 → x_1 → x_0
                    └── 只跑这段 ──┘
截断点:  T_trunc = ceil(trunc_tau × T_total) = ceil(0.2 × 20) = 4
```

截断起点的构造沿用 v1 Eq3：

```
x_T = √ᾱ_T · a_k + √(1 − ᾱ_T) · ε,   ε ~ N(0, I),  T = T_trunc
```

即"在锚点 `a_k` 上加固定强度的噪声"。`T_trunc` 处 `ᾱ_T = 0.8168`（实测，`T_total=20`），
所以噪声只占约 1/5 的能量——起点仍然是一条像样的轨迹。

好处有三个：步数从 20 降到 2（延迟与训练成本都降一个量级）、起点在数据流形附近
（不需要学"从噪声到轨迹"这段最难的映射）、锚点本身就是物理可行的单轨模型 rollout。

### 6.2 语义锚点库

8 条锚点由 4 个物理量参数化：`(v0, yaw_rate, accel, lat_shift)`，用单轨模型 rollout：

```
x_{k+1} = x_k + v_k · cos(ψ_k) · dt
y_{k+1} = y_k + v_k · sin(ψ_k) · dt + Δlat_k · smoothstep(k)
v_{k+1} = v_k + a_k · dt
ψ_k     = atan2(Δy, Δx)          # 由路径差分反推，见 §6.4
```

`step` 让变道锚点的横移平滑起止，避免第一步就跳一个车道宽。

| # | 名称 | v0 (m/s) | yaw_rate (rad/s) | accel (m/s²) | lat_shift (m) | 8 s 末点 (m) |
|---|---|---|---|---|---|---|
| 0 | 直行 | 10.0 | 0 | 0 | 0 | (80.0, 0.0) |
| 1 | 加速 | 6.0 | 0 | +0.8 | 0 | (75.2, 0.0) |
| 2 | 减速 | 10.0 | 0 | −1.0 | 0 | (46.0, 0.0) |
| 3 | 左转 | 10.0 | +0.2 | 0 | 0 | (31.5, +29.4) |
| 4 | 右转 | 10.0 | −0.2 | 0 | 0 | (31.5, −29.4) |
| 5 | 左变道 | 10.0 | 0 | 0 | +3.5 | (80.0, +3.5) |
| 6 | 右变道 | 10.0 | 0 | 0 | −3.5 | (80.0, −3.5) |
| 7 | 跟车 | 3.0 | 0 | 0 | 0 | (24.0, 0.0) |

锚点存为 **buffer**（不参与训练），另有一个形状 `[M, T, 2]` 的**可学习 residual**
（零初始化，仅 512 参数），让模型能微调锚点形状而不必推翻物理先验。

`AnchorPrior` 还提供 `nearest(gt_norm) -> (idx, x0)`，训练时用来算意图标签。

**为什么从 6 条加到 8 条**：8 s 时域下"加速 / 减速"区分度变得很重要（4 s 内两者终点
只差十几米，8 s 能差 30 m 以上），单靠"直行 + 跟车"覆盖不住。

`smoke_test.py` 的第 [12] 节会对这张表做几何自检（末点位置、航向、单调性）。

### 6.3 去噪器：`TruncDiffusionHead`

每个块 = waypoint 自注意力 + 场景交叉注意力 + FFN，走 **predict-offset** 参数化：
网络预测的是"相对锚点的偏移"，不是绝对坐标。三个理由：

1. 偏移量小（米级），回归目标方差小，收敛稳；
2. 隐含"锚点已经对"的先验，符合 D2；
3. 与 v1 的 Eq4 目标（`Δ_θ ≈ τ_gt − a_k`）一致。

输出头**零初始化**：

```python
nn.init.zeros_(self.out.weight)
nn.init.zeros_(self.out.bias)
```

于是训练第一步网络输出恒为 0，去噪结果就等于锚点本身。三个好处：

1. **初始模型输出的是一条物理可行的轨迹**（锚点是单轨模型 rollout 出来的），
   哪怕训练立刻中断，也不会输出乱飞的轨迹；
2. **损失从"锚点误差"起步**，网络只学残差，收敛更快；
3. **避免早期把轨迹推飞**——若输出头随机初始化，第一步的 offset 量级可能很大，
   `smooth` 项会直接爆掉。

副作用：`smoke_test` [5] 检查梯度时，`head.out.weight` 的梯度存在但**权重本身是 0**，
所以任何"按权重绝对值判断是否学习"的检查都会误判。这是 [5] 用 `.grad.norm()`
而不是 `.weight.norm()` 的原因。

### 6.4 航向必须由路径差分推出

早期版本对变道锚点直接积分 `ψ = ∫ω dt`，`ω = 0` 于是 `ψ ≡ 0`，但轨迹在横向平移
3.5 m——等于一辆"斜着平移"的车。这会同时污染三处：

1. **`smooth` 损失**：横向位移被当成 0 加速度处理，惩罚项失真；
2. **`heading` reward 项**：航向与位移方向不一致，得分错误；
3. **下游 MPC**：拿到自相矛盾的姿态序列。

修复方式：航向统一由相邻点位移反推 `ψ_k = atan2(y_{k+1}−y_k, x_{k+1}−x_k)`。
修复后变道锚点的末点航向从 `0.0°` 变成 `±0.5°`（见 §14.2 的 [12] 节输出）。

这也是内部只预测 `(x, y)`（`traj_dim=2`）的原因：航向是位置的函数，不是独立变量，
少预测两维还顺带避免了 `sin/cos` 归一化的一致性校验。

### 6.5 DDIM 与两种随机性

| 参数 | 值 | 语义 |
|---|---|---|
| `num_steps`（推理） | 2 | DDIM 更新步数，导出时必须固定 |
| `eta_eval` | 0.0 | 采样 `t_prev` 时取 DDIM 确定性路径，推理用 |
| `eta_train` | 1.0 | 训练/RL 探索时 η=1，退化成 DDPM 式随机去噪，才有组内方差 |
| `η` 实测 | — | `η=0` 确定性 ✓ / `η=1` 随机探索 ✓（`smoke_test` [12] 断言） |

DDIM 更新式（`ᾱ` 为累积噪声调度）：

```
x_prev = √ᾱ_prev · x̂_0 + √(1 − ᾱ_prev − σ²) · ε_θ + σ · ε,   σ = η·√((1−ᾱ_prev)/(1−ᾱ_t))·√(1−ᾱ_t/ᾱ_prev)
```

`η=0` 时 `σ=0`，只剩确定性两项，同一输入必然同一条轨迹——这是评估可复现的前提。

### 6.6 时间编码的 dtype 陷阱

```python
def timestep_embedding(t, dim, max_period=10000.0):
    t = t.reshape(-1).to(torch.float32)      # ← 必须强转
    ...
```

`t` 必须是 **float32 的 `[B]` 张量**。三种常见事故：

| 写法 | 后果 |
|---|---|
| 传入 Python float | `t[:, None]` 直接报错 |
| 传入 int 张量 | 昇腾上 `cos/sin` 的 dtype 不一致，编译期报错或静默降精度 |
| 传入 bf16 张量 | 高频分量在 bf16 下被量化，时间编码几乎失去区分度 |

在 NPU 上 bf16 训练时要特别注意：外层用 bf16，进 `timestep_embedding` 前先转 fp32，
算完再转回 bf16 与主分支相加。编码方式为 Fourier 特征
`[cos(t·fᵢ), sin(t·fᵢ)]`，`fᵢ = exp(−ln(10000)·i/(d/2))`，再经两层 `Linear + SiLU`
投到 `d_model` 后**广播加到每个轨迹点 token 上**（`t_emb_dim = 64`）。

---

## 7 轨迹表示与 nuPlan 对齐

### 7.1 表示

| 项 | 取值 |
|---|---|
| 张量 | `[B, 16, 4]`（对外）/ `[B, 16, 2]`（内部去噪） |
| 每点 | `(x, y, sinθ, cosθ)` |
| 时域 | 8 s |
| 采样 | 2 Hz（`traj_dt = 0.5`） |
| 坐标系 | 自车系，x 前 y 左 |
| 评测口径 | L2 @ 1/2/3/4/5/6/8 s，`tools/eval_mmengine.py` 与训练验证逐时域打印 |

### 7.2 归一化尺度的选择

`traj_scale = 50.0`，8 s 直行末点约 `80/50 = 1.6`，**不压到 [-1, 1]**。三个理由：

1. 扩散损失对输出幅度不敏感，压不压到 1 对收敛没影响；
2. 压缩会等比缩小所有位移，等于把噪声强度的相对量级放大——要重新标定；
3. 1.6 这个数值对 `smooth_l1` 也不构成数值问题。

如果后续要和 nuPlan 官方 `InterpolatedTrajectory` 做逐点比对，可以把 `traj_scale`
改成 80 让末点落在 1.0，但要同步重标定噪声强度（见 §12.4）。

### 7.3 逐时域 L2 才是有效指标

```
l2@1s=1.59 2s=3.22 3s=4.96 4s=6.96 5s=9.29 6s=11.97 8s=18.30
```

单个平均 L2 会被长时域稀释，看不出模型从哪一段开始发散。逐时域能直接定位：
上例中 6 s 后误差加速上升，说明长时域外推是主要瓶颈。

### 7.4 与 nuPlan 的差异（诚实清单）

| 项 | nuPlan | 本模块 | 影响 |
|---|---|---|---|
| 时域 / 频率 | 8 s @ 2 Hz | 一致 | — |
| 坐标系 | ego frame | 一致 | — |
| 前瞻点 `start` | 可含当前点（10 点） | 纯未来 16 点 | 对接时需注意索引 |
| 朝向表示 | 绝对 yaw | `(sinθ, cosθ)` | 转换无损 |
| 多模态评测 | minADE / minFDE / MissRate | 仅 L2（单一选优结果） | **指标不可直接比**（见 §17） |
| 场景筛选 | 官方 scenario tag | 无 | 无法按场景类型归因 |

**最重要的一条**：目前只报"选优后轨迹"的 L2，没有 minADE 类多模态指标。
这意味着即使 8 条候选里有 1 条很好，只要选错就全算错。评审时不能拿这个数字
和 nuPlan benchmark 直接比。

---

## 8 损失函数

### 8.1 三项

Stage A 的损失（`TrainConfig` 里的权重，`models/loss.py`）：

| 项 | 权重字段 | 默认 | 公式 / 含义 |
|---|---|---|---|
| `rec` | `w_rec` | 1.0 | `smooth_l1(Δ_θ, τ_gt − a_k)`，predict-offset 的重建损失（v1 Eq4） |
| `smooth` | `w_smooth` | 0.1 | 在**干净**的 `x̂_0` 上算加速度 / jerk / 横向加速度超限的软惩罚 |
| `s_bce` | `w_s` | 0.5 | 意图分数 `s_k` 的 BCE（正模态 = GT 最近锚点），撑开多模态 |

用 `smooth_l1`（β=1.0）而不是 MSE：GT 里有少量急刹/急转样本，MSE 会被这些离群点
主导，`smooth_l1` 在 |error| > 1 时退化为线性，鲁棒性更好。

实测一次前向（`smoke_test` [4]，默认 8.87 M）：

```
rec_loss     0.00204
smooth_loss  0.00000
s_bce_loss   0.70592
total_loss   0.35499
```

注意 `rec` 只有 0.002 而 `s_bce` 有 0.71：意图分数是 8 分类，初始接近
`log(2) ≈ 0.69`（8 个 sigmoid 各自接近 0.5），这是**正常**的起点。看训练是否有效
要看它往下走。

### 8.2 为什么必须有意图分数损失

单条 GT 的情况下，重建损失的最小二乘最优解是条件均值：

```
Δ* = argmin E‖Δ − (τ_gt − a_k)‖² = E[τ_gt − a_k | 场景]
```

也就是说，**模型会退化成回归到平均偏移**，把多模态分布压平。这在规划里是灾难：
左转和右转的平均是直行，直行撞向对面来车。

意图分数头强制网络对"当前该走哪一类"给出离散判断，把分布重新撑开。它有三个用途：

1. 训练时提供多模态监督；
2. 推理时作为 `prior` 决策模式的打分依据；
3. `veto_then_learned` 模式下作为规则否决后的排序依据之一。

> v1 用的是"锚点分类 CrossEntropy"（`anchor_loss`），v2 换成"意图分数 `s_k` 的 BCE +
> `score_head`"——区别在于分数不是互斥 softmax，而是每模态独立的可行性打分，
> 且这份分数由选择器的 fine 头继续细化（§9.2）。

### 8.3 smooth 的正确算法（bug 复盘）

**错误实现**（早期版本）：

```python
x_mid  = (1 - t)·x0 + t·x1      # 干净
x_pred = x_mid + v_pred          # 含网络预测
loss   = accel_penalty(x_pred)   # 直接对含噪轨迹求二阶差分
```

现象：`smooth_loss` 恒为 **201.0**，不随训练下降。

原因：`v_pred` 是网络输出的速度场/偏移，量级约等于 `x1 − x0`（几十米），
把它当成"位置扰动"去求二阶差分，算出来的是噪声的二阶差分，与真实加速度无关。

**正确实现**：先在干净锚点上走一步得到 `x̂_0`，再在 `x̂_0` 上差分算加速度。

修复后同一场景的 `smooth_loss` 从 **201** 降到 **0.0**（上表实测值）。

教训：**偏移量不是位置扰动。** 任何对"轨迹"做运动学计算的地方，都必须是反归一化后
的干净轨迹；训练内部要算就得先重建 `x̂_0`。

### 8.4 权重怎么定

| 权重 | 值 | 依据 |
|---|---|---|
| `w_rec` | 1.0 | 基准，其他项相对它定 |
| `w_smooth` | 0.1 | 舒适性是软约束，过大抑制必要机动 |
| `w_s` | 0.5 | 太小则多模态退化，太大则干扰回归 |

调参经验：如果 8 条候选高度相似（`anchor_probs` 接近均匀但轨迹雷同），`w_s` 太小；
如果把验证 L2 压不下去，`w_s` 可能过大。

---

## 9 推理与决策

### 9.1 生成器不负责"挑哪条"

截断扩散只负责**生成** M=8 条候选，必须另配一个决策规则。本仓库提供 5 种，
由 `InferConfig.select_mode` 选择（`models/planning_model.py::_decide`）：

| `select_mode` | 依据 | 额外开销 | 优点 | 缺点 |
|---|---|---|---|---|
| `veto_then_learned`（**默认**） | 规则硬否决剔除 + `SimpleSelector` fine 排序 | 一次打分 + 一次选择器 | 安全下限有保证，优劣由学习决定 | 仍需维护否决项 |
| `reward` | 规则打分（v1 默认，保留作消融基线） | 一次打分 | 完全可解释、分项可打印 | 权重靠人调 |
| `learned` | 仅 `SimpleSelector` fine 分数 | 一次选择器 | 纯学习、无规则依赖 | 没有安全兜底 |
| `prior` | 意图分数 `s_k` | 0 | 零开销 | 没学过安全 |
| `none` | 不选，8 条全返回 | 0 | 下游可自行融合 | 调用方要处理多模态 |

```bash
python inference.py --select reward                  # 纯规则
python inference.py --select veto_then_learned       # 默认：规则否决 + 学习排序
python inference.py --select none                    # 只生成，不决策
```

### 9.2 两阶段选择器

`SimpleSelector`（`selector.py`，`selector_layers` 层交叉注意力）是 v2 §4.6 的简化版：

```
fine = selector(traj_n, scene, scene_mask)      # [B, M] 每条候选一个细分数
score = fine[topk(...)]                          # score_topk = 3，只看前 k 名
```

- 输入是**候选轨迹 + 场景 token**，不是预先算好的标量特征，所以能利用几何关系；
- `score_topk = 3` 表示只对 top-k 候选做精细打分，其余直接落选，省算力；
- 它的参数（794,881，9.0%）比 `score_head` 大得多，是"学习式决策"的主要容量。

### 9.3 `veto_then_learned` 的语义

```python
hard   = scorer.score(traj_m4d, batch)["hard"]      # 规则判定哪些不可行
scores = torch.where(hard, -1e4, fine)              # 否决项直接压到最低
```

**规则只管"能不能走"，优劣交给学出来的 fine 分数。** 相比纯 `reward`，它避免了
权重调参的主观性；相比纯 `learned`，它保证了安全下限；相比纯 `prior`，它多看的是
整条轨迹而不是只看意图类别。

### 9.4 实测输出

`python inference.py --checkpoint <ckpt> --show_all` 在 mock 场景（直路）：

```
--- frame 0 ---
candidates: 8, steps: 2, select: veto_then_learned
  [0] 直行     score=  1.501 p=0.049 end=( 80.21,   0.46)
  [1] 加速     score=  1.391 p=0.156 end=( 75.40,   0.46)
  [2] 减速     score=  0.801 p=0.255 end=( 46.23,   0.45)
  [3] 左转     score=-100.000 p=0.069 end=( 31.70,  29.78)
  [4] 右转     score=-100.000 p=0.053 end=( 31.64, -29.19)
  [5] 左变道    score=-100.000 p=0.204 end=( 80.21,   3.97)
  [6] 右变道    score=  1.359 p=0.123 end=( 80.20,  -3.04)
  [7] 跟车     score=  0.327 p=0.092 end=( 24.23,   0.42)
selected -> score=1.501 end=(80.21, 0.46)
```

三点值得注意：

1. **左转/右转/左变道被判碰撞**，符合预期——mock 场景是直路，转弯轨迹必然出界。
   这说明规则门禁工作正常。
2. **`p` 与 `score` 完全不同步**：`p` 最高的是"减速"（0.255），得分最高的是"直行"。
   这正是 `prior` 和 `veto_then_learned` 两种模式的差异体现。
3. **`p` 是训练出来的意图先验**，在 mock 数据上没收敛（接近均匀），真实数据训练后
   应集中在少数几个模式上。

---

## 10 reward 打分系统

### 10.1 定位

**它不是网络，也不参与训练。** 里面装的是规则型规划器的知识，有三个性质：

1. **不参与训练**（§11 的实验性阶段除外）——它没有梯度；
2. **不是网络**——纯几何计算，可逐项打印；
3. **不可被学习替代**——碰撞是不可微二值事件，且单车 GT 里碰撞样本趋近于 0。

两个用途：推理时做门禁/选优、评测时当指标。

| | 生成器（扩散头） | reward |
|---|---|---|
| 来源 | 从数据里学的 | 人写的规则 |
| 作用 | 生成**合理**的候选（数据流形上） | 保证候选**安全合规** |
| 可微 | 是（训练时） | 否（推理时用） |
| 可解释 | 否 | 是（分项分数可打印） |

### 10.2 十六个分项

阈值取自 `reward/defaults.py`（`REWARD_SPEC`）：

| # | 分项 | 类型 | 公式 / 判定 | 阈值 | 权重 |
|---|---|---|---|---|---|
| 1 | `collision` | penalty+**hard** | 软惩罚 `(1.7 − d)₊` 的时间均值；**硬否决 `d < 1.2`** | 软 1.7 / 硬 1.2 | 5.0 |
| 2 | `boundary` | penalty+**hard** | 到最近地图车道折线距离 `> hard_offset` | 6.0 | 3.0 |
| 3 | `ttc` | penalty | 走廊内目标 TTC `< safe_ttc`；`hard_ttc` 时升为硬否决 | 1.5 / 0.3 | 2.0 |
| 4 | `drivable` | penalty | `(到中心线距离 − max_offset)₊` 的时间均值 | 2.5 | 3.0 |
| 5 | `speed` | penalty | 逐点速度 `amax > 限速`（无地图时用 `default_limit`） | 15.0 | 1.0 |
| 6 | `traffic_rule` | penalty+**hard** | 红灯且轨迹越过停止线 | — | 5.0 |
| 7 | `accel` | penalty | **加速度模长** `‖a‖ > max_acc` | 2.5 | 0.5 |
| 8 | `jerk` | penalty | 加加速度 `> max_jerk` | 5.0 | 0.5 |
| 9 | `lat_acc` | penalty | 横向加速度 `> max_lat_acc` | 2.5 | 0.5 |
| 10 | `curvature` | penalty | 曲率 `> max_kappa` | 0.15 | 0.5 |
| 11 | `reverse` | penalty | 纵向速度 `< min_forward_speed` | −0.2 | 2.0 |
| 12 | `center` | penalty | 偏离中心线均值（软） | — | 1.0 |
| 13 | `heading` | penalty | 航向与路由/车道方向偏差 | — | 0.5 |
| 14 | `route` | penalty | 到导航路由距离 | — | 1.0 |
| 15 | `progress` | **reward** | 终点在路由方向上的投影 `x_T · û` | — | 1.0 |
| 16 | `goal` | penalty | 终点距路由终点 | — | 1.0（默认**关**） |

所有分项先除以各自的 `norm`（把量纲拉回 O(1)），再乘权重。**默认不做 `clamp(0,1)`**——
只有配置里显式写了 `clamp` 才会截断单项贡献上限。总分：

```
score = Σ_reward w_i · (r_i / norm_i) − Σ_penalty w_j · (p_j / norm_j)
```

### 10.3 SceneContext：预计算共享量

16 个分项如果各自做差分，会重复算 16 次。`SceneContext` 在构造时算一次：

| 字段 | 含义 | shape |
|---|---|---|
| `pos` | 位置 | `[B,M,T,2]` |
| `yaw` / `sin` / `cos` | 航向 | `[B,M,T]` |
| `vel` / `speed` | 速度 | `[B,M,T,2]` / `[B,M,T]` |
| `acc` / `acc_mag` | 加速度 | `[B,M,T,2]` / `[B,M,T]` |
| `jerk` | 加加速度 | `[B,M,T]` |
| `yaw_rate` | 横摆角速度 | `[B,M,T]` |
| `lat_acc` | 横向加速度 | `[B,M,T]` |
| `curvature` | 曲率 | `[B,M,T]` |

另外提供访问器 `lane_pts()` / `lane_mask()` / `route()` / `boxes()` / `agent_mask()`，
把 batch 里的地图与目标转成统一的 `[B,M,·]` 形态供各分项使用。

`dt` 从 `cfg.model.traj_dt` 读取（不是硬编码 0.5）——改采样率时所有微分量才对。

### 10.4 扩展机制

```python
# reward/terms.py
@register
class MyTerm(RewardTerm):
    name = "my_term"
    kind = "penalty"            # 或 "reward"

    def compute(self, ctx):
        value = ctx.pos[..., 0].amax(-1)      # [B, M]
        hard  = None                          # 或 [B, M] bool
        info  = {"mean": value.mean().item()}  # 诊断信息，会进 describe()
        return value, hard, info
```

然后在 `reward/defaults.py` 的 `REWARD_SPEC["terms"]` 里加一行默认配置。
`RewardScorer` 通过 `TERM_REGISTRY` 自动发现，**不需要改其他任何文件**。

### 10.5 三级配置合并与硬否决

```
reward/defaults.py   →   --reward-config xxx.toml   →   spec_overrides 字典
      （默认值）                  （文件覆盖）                  （代码覆盖）
```

后一级只覆盖写了的键（`deep_merge`），未写的保持上一级：

```toml
# my_reward.toml（只需写要改的项）
[terms.collision]
weight = 8.0
safety_margin = 0.8

[terms.jerk]
weight = 0.2

[terms.reverse]
enabled = false
```

运行时也可改：

```python
scorer = RewardScorer(cfg)
scorer.set_weight("progress", 2.0)
scorer.enable("goal", True)       # 会真正重建 / 移除该分项实例
print(scorer.describe())          # 打印当前全部生效配置

out = scorer.score(traj4d, batch) # traj [B,M,T,4] 米制
out["score"]                      # [B,M]
out["hard"]                       # [B,M] 是否硬否决
out["terms"]["collision"]         # 每个分项的值，便于调参和可视化
```

`enable()` 早期只改了 `spec` 没重建实例，是个 no-op；现在会重建或移除，`smoke_test` [9] 覆盖了这条。

**硬否决**：`hard` 项触发时直接给 `hard_violation_score = -100.0`，一票否决。
为什么不用"很大的权重"：权重式惩罚在极端场景下会被其他项抵消（比如一条撞车的轨迹
因为 `progress` 高而总分不低）。一票否决在语义上更清晰，也不会让权重调参变敏感——
你永远不需要为了压住碰撞把 `collision` 权重调到 100。

### 10.6 三个实测 bug 复盘

#### 10.6.1 padding 目标被当成障碍物

**现象**：8 条候选全部 `score = -100`，包括明显安全的直行。

**原因**：`max_agents = 32`，实际只有 12 个目标，其余 20 个槽位是全零。
全零框 = 位置 (0,0)、尺寸 (0,0) 的 OBB，正好落在自车原点。于是每条轨迹在第 0 点
都与"障碍物"距离 0 → 全部判碰撞。

**修复**：`collision` / `drivable` / `point_to_polyline_dist` 增加 mask 参数，
无效元素距离返回 `BIG = 1e4`。

```python
d = point_to_obb_dist(pts, boxes)           # [B,M,T,N]
d = torch.where(agent_mask[:,None,None,:], d, BIG)
```

#### 10.6.2 TTC 在相邻车道误报

**现象**：直行轨迹的 TTC 项贡献 −1.077，但正前方没有任何车。

**原因**：邻车道一辆车横向距离 3.5 m、纵向接近速度 11 m/s，算得 TTC = 0.35 s。
TTC 公式本身没错，错在**没有限定"本车道走廊"**。

**修复**：加 `corridor_half_width = 2.0` 的横向过滤器，只有横向距离在走廊内的目标
才计入 TTC。修复后该场景 TTC 贡献变为 0。

#### 10.6.3 `goal` 项在长路由上是常数偏移

**现象**：8 条候选的 `goal` 项都在 −2.1 附近，把真实差异淹没了。

**原因**：8 s 轨迹最多走 80 m，而路由总长可能几百米，8 条候选距离终点的差只有几米，
相对总长可以忽略，于是每项贡献近似恒定。

**修复**：默认 `enabled: False`。这是一个"看起来合理但实际有害"的项——它对短程场景
有效，对长程场景只是噪声。需要在配置里按场景类型启用。

---

## 11 策略优化（Stage B，可选）

### 11.1 动机与边界

监督训练只会模仿数据里的平均行为，无法把"规则偏好"（宁可绕一点也别贴着障碍物走）
压进模型。自然的想法是拿 §10 的规则打分当反馈信号反传。

**先给结论**：机制已完整实现并通过数值验证，但在当前 mock 数据上**没有可复现的
正收益**（§11.6）。默认关闭（`GRPOConfig.enabled = False`）。

### 11.2 前提：必须能算 log π

GRPO / PPO 的核心是重要性比 `ρ = exp(log π_θ − log π_old)`。扩散是随机过程，
严格对数似然要走变量替换：

```
log p(τ) = log p(τ_T) − Σ_t log det(∂x_{t-1}/∂x_t)
```

散度要对 `T×D = 32` 维求 Jacobian 迹，每步 2~4 次反向，再乘 M=8，训练成本翻十几倍。
三条可行路线：

| 路线 | 做法 | log π | 代价 | 评价 |
|---|---|---|---|---|
| ODE→SDE | 每步加噪，高斯转移概率累乘 | 精确 | 重写采样器 | 最贴近论文，最重 |
| **逐步高斯**（本仓库采用） | DDIM 每步后验 `q(x_{t-1}|x_t,x_0)` 本身是高斯的，直接累乘 | 闭式精确 | 与普通采样持平 | 实现最省，`models/policy.py` |
| **AWR/RWR** | `softmax(A/T)` 加权回归 | 不需要 | 最低 | 最稳但信号弱，未实现 |

本仓库实现的是第二条：`stepwise_log_prob`（η=1，DDPM 式）与
`stepwise_log_prob_ddim`（η=0，确定性后验），`smoke_test` [11] 用
`torch.distributions` 逐点对齐，实测 `max|diff| = 4.88e-04`。

### 11.3 三项混合：IL 一直开着当锚

```
L = il_coef · IL(μ_θ, GT) + rl_coef · RL(−A·log π) + KL(μ_θ, μ_ref)
```

`GRPOConfig` 里 `il_coef = 0.15`，`step_gamma = 0.9`（去噪链折扣），
`trunc_floor = -1.0`（截断优势下限）。三个可迁移技巧：

**① 优势只保留正值（`truncate_advantage`）**

连续动作空间里，负优势要把 μ 推向"远离该样本"的方向，但那个方向**是任意的**——
不像离散 token 有"另一条合法路径"。这个不可控推力极易把均值推出数据流形。
只保留正优势等价于 best-of-group 自模仿，方向可控、方差低。代价是信号利用率减半；
全组皆差时无梯度，靠 IL 项兜底。

**② RL 项用 `−exp(log π − log π.detach())·A`**

```python
term = -torch.exp(logp - logp.detach()) * adv
# 前向值恒等 1，反向 = -A · ∂logπ/∂θ   （精确的 REINFORCE 梯度）
```

好处是**不需要保存 old log π、不需要重要性比**，彻底不存在 ratio 爆炸。`smoke_test`
[11] 断言了"前向恒等"这条性质（`loss(优势↑概率↑)=-0.0322`、`loss(反向)=+0.0322`）。

**③ KL 用 μ 空间 L2 代替 log π 散度**

两个同 σ 的高斯策略，`KL = ‖Δμ‖² / 2σ²`，所以约束 `‖Δμ‖²` 等价于约束 KL，
但没有 `1/σ²` 放大，也不需要 k3 估计。

另外搬了两个小机制：**去噪链折扣 `γ^{n-1-i}`**（最后一步权重最大）与
**组内零方差整组清零**（`degenerate` 比例会打印出来）。

### 11.4 分组必须同分布（关键发现）

PnP 的组是"同一场景、同一高斯先验的 16 次噪声采样"，**同分布**。本模型有 8 个语义
锚点（直行/左转/跟车…），它们是 **8 个不同的分布**。

若把 8 个锚点放进同一个组做 z-score：

1. 多数样本接近组均值时会**同时拿到正优势**；
2. 更新把 μ 推向这些样本的**平均**；
3. 轨迹空间的"平均" = 骑在两条车道中间 = **必撞**。

实测印证：跨锚点分组在 lr 3e-5 下三次重跑，eval 变化为
**−50.6 / −4.0 / −4.8**，其中一次把硬否决率从 41% 打到 91%。

因此引入 `samples_per_anchor`（配置项，默认 4）：每个锚点采 R 条噪声样本，
组 = 锚点内的 R 条。最坏情况从 −50.6 收到 −18.2，但仍未转正。

### 11.5 实验协议

| 项 | 设置 |
|---|---|
| 数据 | `mock_dataset`，训练 16 场景 / 评估固定 16 场景 |
| 起点 | 同一个 SFT checkpoint（5 epoch） |
| 评估指标 | 确定性 μ_θ 在固定评估集上的**平均 reward** 与**硬否决率** |
| 随机性 | batch 顺序 + 采样噪声；关键配置跑 3 次看分布 |
| 步数 | 40 / 60 / 100 步 |

**为什么强调"固定评估集"**：训练数据每个 batch 都是随机场景，用滚动 reward 判断好坏
会被场景难度淹没。第一版实验就是这么被误导的（见下面更正记录）。

### 11.6 实测结果

同一 SFT 起点：`eval reward = −40.792`，`hard_rate = 41.41%`。下表是**变化量**：

| 配置 | reward Δ | 硬否决 Δ | 判定 |
|---|---|---|---|
| 跨锚点，lr 1e-5，100 步 | −0.77 | +0.78% | 持平 |
| 跨锚点，lr 2e-5 | −4.79 | +4.69% | 变差 |
| 跨锚点，lr 3e-5 | −0.02 | 0 | 持平 |
| 跨锚点，lr 5e-5 | −0.78 | +0.78% | 持平 |
| 跨锚点，lr 1e-4 | **−40.25** | +39.8% | 崩溃 |
| 跨锚点，lr 3e-4 | **−58.43** | +57.8% | 崩溃 |
| 跨锚点 lr 3e-5，三次重跑 | **−50.6 / −4.0 / −4.8** | 波动巨大 | 不可复现 |
| 锚点内 R=4，lr 3e-5，三次 | −0.72 / −18.2 / −5.58 | 仍为负 | 未转正 |
| `rwr` lr 1e-5 | −0.78 | +0.78% | 持平 |

**结论：没有任何一种配置带来可复现的提升。** 最好情况是噪声范围内持平，最坏是策略崩溃。

> **更正记录**：更早的版本写过"RWR 在 lr 1e-5 下有 +2.37 的稳定正收益"。
> 那是**单次运行**的结果，换一个 SFT checkpoint 后同配置变为 −0.78。
> 该结论不成立，已改为多次重跑的统计口径。

### 11.7 为什么没有提升：三个原因

**1. 奖励是噪声的奖赏，不是行为的奖赏。**
采样噪声 σ=0.01（约 0.5 m）几乎不改变某条候选是否碰撞，因此组内差异主要由**运气**
决定。把 μ 推向"运气好的那次采样"，本质是在拟合噪声。PnP 成立的前提是它从宽先验
整条采样，不同样本**行为确实不同**。

**2. 不存在合适的 σ。**
σ 大到能改变行为（0.05 ≈ 2.5 m）就全部撞车、组内方差为 0（实测 `degenerate=1.00`）；
σ 小到能存活（0.01）就几乎没有行为差异。

**3. mock 数据本身太差。**
确定性候选已有 41% 撞车，可行域太窄，梯度里几乎没有"策略"成分。

### 11.8 启用条件与根本限制

机制保留（梯度验证过、数值稳定、可复现运行），但**不建议当前启用**。启用前提：

1. 真实数据 SFT 后，确定性候选的硬否决率 < 10%（可行域足够宽）；
2. 有规模足够的评估集，能把 ±2 的 reward 差异与场景噪声区分开；
3. 组内样本行为确实不同（必要时改用宽先验整条采样，而非围绕 μ 抖动）。

在此之前，推理期的规则门禁 + 学习排序已经提供了全部安全保障，且零训练成本。

**根本限制**：这是**开放式（open-loop）偏好优化**：轨迹不会被执行，模型学的是
"该场景下规则分高的轨迹"，而不是"这个动作会带来什么后果"。即使上述问题都解决，
也**不能代替闭环评测**，也学不到"减速 2 秒后前车会变道"这类长时序因果。

---

## 12 训练流程

### 12.1 两阶段

| 阶段 | 配置 | 目标 | 冻结 |
|---|---|---|---|
| Stage A | `configs_mmengine/sft_9m_nuplan.py` / `sft_100m_nuplan.py` | 截断扩散 IL（rec + smooth + 意图 BCE） | — |
| Stage B | `configs_mmengine/grpo_100m_nuplan.py` | 锚点内 GRPO + 截断优势 | 感知/锚点/选择器，只更新去噪器 |

两阶段都走 MMEngine `Runner`：优化器、梯度裁剪、日志、断点、best checkpoint 全由
Runner 管理，`configs_mmengine/_base_/` 下是 `model / dataset / schedule / runtime`
四块基配置。

### 12.2 命令

```bash
# 训练前提自检
python tools/preflight.py -c configs_mmengine/sft_100m_nuplan.py --step

# Stage A
python train_mmengine.py configs_mmengine/sft_100m_nuplan.py

# Stage B（用 Stage A 权重初始化）
python train_mmengine.py configs_mmengine/grpo_100m_nuplan.py --cfg-options model.init_from=work_dirs/sft_100m_nuplan/epoch_30.pth

# 评估
python tools/eval_mmengine.py configs_mmengine/sft_100m_nuplan.py --checkpoint "work_dirs/.../best_plan_l2_sel@8s_epoch_N.pth"

# 冒烟测试（不需要数据、不需要训练）
python smoke_test.py
```

### 12.3 超参

| 参数 | 默认 | 说明 |
|---|---|---|
| `lr` | 2e-4 | AdamW，warmup + cosine |
| `weight_decay` | 0.01 | AdamW 权重衰减 |
| `grad_clip` | 1.0 | 梯度裁剪范数 |
| `warmup_iters` | 200 | 线性 warmup 步数 |
| `w_rec` | 1.0 | 重建损失 |
| `w_smooth` | 0.1 | 舒适性 |
| `w_s` | 0.5 | 意图分数 BCE |
| `comfort_lat_acc` | 2.5 | 舒适性横向加速度阈值（m/s²） |
| `comfort_jerk` | 5.0 | 舒适性 jerk 阈值（m/s³） |
| `modality_dropout_p` | 0.1 | 模态丢弃概率 |
| `num_steps`（推理） | 2 | 1 步更快，2 步更准 |
| `T_total` / `trunc_tau` | 20 / 0.2 | 截断点 `T_trunc = 4` |

### 12.4 训练日志解读

MMEngine 的日志（`val/plan_l2_sel@8s`、`val/plan_l2_best@8s`、`val/plan_reward`、
`val/plan_hard_rate`）之外，注意看逐时域 L2：

```
epoch 0 done | loss=1.4606 | val_l2=8.321m | val_reward=1.549 | 1.5s
           l2@1s=1.59 2s=3.22 3s=4.96 4s=6.96 5s=9.29 6s=11.97 8s=18.30
epoch 1 done | loss=1.3636 | val_l2=9.654m | val_reward=1.526 | 2.5s
           l2@1s=1.41 2s=2.97 3s=4.98 4s=7.51 5s=10.59 6s=14.21 8s=23.18
```

| 字段 | 含义 | 怎么看 |
|---|---|---|
| `loss` | 三项加权总和 | 看趋势不看绝对值 |
| `rec` | 主损失 | 应稳定下降；若长期 >0.05 说明 lr 或数据有问题 |
| `s_bce` | 意图分数 | 从 `≈0.69` 起步，缓慢下降 |
| `val_l2` | 验证集平均 L2（米） | 8 s 时域下 8~12 m 属正常 |
| `val_reward` | 验证集平均 reward | 与 `val_l2` 应正相关 |
| `l2@Ns` | 逐时域 L2 | **最有信息量的指标** |

**关于 `val_l2` 的波动**：上面 epoch 0→1 从 8.32 m 涨到 9.65 m，这**不是发散**，
是验证集只有 4 个场景、且 mock 数据本身随机。真实训练必须用足够大的验证集，
否则单看这个数会被噪声误导（和 §11 的教训同源）。

**关于 `l2@1s` 高于 `l2@8s` 的一半**：上例 `1s=1.59`，按匀速外推 8 s 应约 12.7 m，
实际 18.30 m——说明误差是**超线性**累积的，长时域是主要瓶颈。

### 12.5 常见问题

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `rec` 长期不降 | lr 太小 / 数据归一化不一致 | 检查 `traj_scale` 与 GT 单位 |
| `smooth_loss` 恒为某常数 | 在含噪轨迹上算差分 | 见 §8.3，必须从干净 `x̂_0` 算 |
| 所有候选 `score = -100` | padding 目标被当障碍物 / 地图范围不足 | 见 §10.6.1；检查 mask |
| 8 条候选几乎相同 | 锚点退化 / `w_s` 太小 | 打印锚点末点自检（§6.2） |
| `anchor_probs` 接近均匀 | 训练不足或 `w_s` 太小 | 提高 `w_s` |
| `GRPO` 组内 `degenerate` 高 | σ 太大导致全撞 / 场景太差 | 见 §11.7 |
| L2 达标但实车撞车 | 开放式指标误导 | 见 §7.4，需要闭环指标 |

---

## 13 性能与部署

### 13.1 参数分解（实测）

`tools/count_params.py`，两个预置档位：

```
8.87 M 配置（d_model=256, n_heads=8, fusion 4 层, head 2×2 层）
  adapter       1,661,184   18.7%
  fusion        3,159,552   35.6%
  head          3,247,874   36.6%   （含 score_head）
  selector        794,881    9.0%
  合计          8,865,803    fp32 33.8 MB    训练前向 982.1 MFLOPs/样本

100.55 M 配置（d_model=768, n_heads=12, fusion 3 层, head 4×2 层）
  adapter      14,813,952   14.7%
  fusion       21,265,152   21.1%
  head         57,362,690   57.0%
  selector      7,103,233    7.1%
  合计        100,551,435    fp32 383.6 MB   训练前向 8,965.0 MFLOPs/样本
```

两个观察：

1. **`head` 与 `fusion` 是主战场**：8.87 M 配置下两者合计 72%，100 M 配置下 `head`
   单项就占 57%（`head_layers` 从 2 加到 4，且 `d_model` 平方级放大）。
2. **adapter 占比随规模下降**（18.7% → 14.7%），说明它更接近"固定开销"。

**手工核算（用于验证"参数没有藏在别处"）**

单个 `SelfAttnBlock`（d=256, h=8, ffn_ratio=4）：

```
q/k/v/out  : 4 × (256×256 + 256)          = 263,168
FFN        : (256×1024 + 1024)
           + (1024×256 + 256)              = 525,568
LayerNorm  : 2 × 2 × 256                   =   1,024
                                    合计   = 789,760
```

据此逐模块相加（8.87 M 配置）：

| 模块 | 构成 | 参数量 |
|---|---|---|
| `fusion` | 4 × 789,760 + LN 512 | 3,159,552 |
| `adapter.agent` | 789,760 + proj 2,816 + time_pos 1,024 + LN 512 | 794,112 |
| `adapter.map` | 789,760 + proj 1,792 + point_pos 2,048 + LN 512 | 794,112 |
| `adapter.navi` | proj 1,024 + pos 2,048 + LN 512 | 3,584 |
| `adapter.ego` | (3,072 + 256) + (65,792 + 256) + LN 512 | 69,376 |
| `anchor`+`anchor_head` | residual `[8,16,2]` 256 + Linear 256×8+8 | 2,312 |
| `head` + `score_head` | 2×2 块 + traj_in + t_mlp + out + score | 3,247,874 |
| `selector` | 1 层交叉注意力 + fine 输出 | 794,881 |
| **合计** | | **8,865,803** |

与 `count_params.py` 的实测总数一致，说明没有隐藏参数或未注册的子模块。

### 13.2 延迟（CPU 单线程，v1 时期实测）

> 下表是 `flow_head` 时期的测量值，**当前截断扩散实现尚未重新测**。数量级可参考，
> 具体数字不要引用。

```
  encode（适配 + 4 层融合）        13.34 ms
  generate_modes（1 步 × 8 锚点）  27.16 ms
  generate_modes（2 步 × 8 锚点）  41.14 ms
  generate_modes（3 步 × 8 锚点）  56.11 ms
  reward 打分（16 项 × 8 候选）     6.87 ms
  端到端 inference（2 步 + 选优）  50.65 ms
```

即**每多一步约 +14 ms**，其中 `encode` 固定占 13.34 ms。这说明：若 NPU 上吞吐吃紧，
第一步该砍的是候选数 M（线性），而不是步数（也线性但影响精度更直接）。

控制频率 10 Hz 对应 100 ms 预算，CPU 单线程已经能跑到 50 ms，说明模型本身足够轻。
但 NPU 上的真实数字取决于算子映射与 bf16 支持，**必须实测**（见 §17 T3）。

优化优先级：

1. 去噪步数占 55%——这是"步数换精度"的直接体现，1 步可省一半；
2. `reward` 的 6.87 ms 里，`point_to_polyline_dist` 是大头（20 条线 × 8 点 × 8 候选 ×
   16 时刻的向量化距离计算），可以考虑先做粗筛（远距离直接跳过）；
3. `encode` 是固定成本，降不下来（除非砍 adapter 参数）。

### 13.3 昇腾部署约束

**1. 形状必须静态。**
所有输入 padding 到固定长度（32 / 20 / 8 / 61），不用 `-1` 维度。`max_agents` 这类
上限一旦确定就不能在部署后变更。

**2. 去噪步数是编译期常量。**

```python
for t, t_prev in zip(ts[:-1], ts[1:]):   # ts 由 num_steps 决定，必须是常量
    x_t = ddim_step(...)
```

导出 OM 时 Python 循环会被展开成静态图。若 `num_steps` 是运行时变量，会导致图爆炸
或导出失败。**不要**给 `num_steps` 加动态配置入口。

**3. 可用算子**（`ops/kernels/`）：`bev_pool_v3`、`scatter_add`、`scatter_minmax`、
`sparse_conv3d`、`unique_voxel`、`grouping`、`knn_query`、`interpolation`、`sparse_max`、
`farthest_point_sampling`。

本项目只用到 `matmul` / `softmax` / `layernorm` / `GELU` / 基础逐元素运算，
**没有依赖任何一个自定义算子**，移植风险低。

**4. bf16 精度。**
去噪链会累积误差。建议权重 bf16、`t` 与 `x` 保持 fp32 的混合精度，并在导出后做一次
fp32 vs bf16 的逐点轨迹对比（8 s 末点偏差应 < 0.5 m）。

**5. 反例。**
`models/parking-spot/models/deformable.py` 约 90 行处有朴素三重 Python 循环，在 NPU 上
会退化成逐元素调度，**绝对不能照搬**。

### 13.4 导出清单

| 项 | 状态 |
|---|---|
| 静态 shape 校验 | 待做 |
| `num_steps` 常量化 | 已满足（配置项，但导出时固定） |
| bf16 精度对齐 | 待做 |
| OM 导出脚本 | 待做 |
| 单帧性能实测 | 待做 |

---

## 14 测试与验证

### 14.1 smoke test 覆盖

`python smoke_test.py` 无需真实数据、无需训练，12 节全覆盖（约 30 秒跑完）：

| 节 | 内容 | 关键断言 |
|---|---|---|
| [1] | 模型构建 | 参数量 8,865,803 |
| [2] | 适配器 | token 形状 `[2,61,256]` |
| [3] | 融合 | 层数 4，形状不变 |
| [4] | 训练前向 | rec / smooth / s_bce 有限 |
| [5] | 反向传播 | 关键层 `.grad.norm() > 0`（含零初始化预热） |
| [6] | 推理 | `[8,16,4]` 候选，DDIM 2 步 |
| [7] | 平滑惩罚 | 锯齿轨迹惩罚 36.25 |
| [8] | 碰撞硬否决 | 碰撞轨迹 −100 |
| [9] | reward 可配置 | 权重 / 开关 / toml 覆盖 / 未知项 / 红灯 |
| [10] | 决策策略 | 5 种模式均可用 |
| [11] | GRPO 数学 | log_prob 对齐、优势截断、前向恒等、端到端反传 |
| [12] | 锚点与调度 | 末点位置、航向、`ᾱ` 调度、DDIM η 行为 |

### 14.2 实际输出（摘要）

```
[1] Building model...
    parameters: 8,865,803 (8.87M)
[2] Perception adapters (输入由上游感知模块提供)...
    tokens     [2, 61, 256]  mask [2, 61]
[4] forward_train (truncated diffusion IL, v1 Eq4)...
    rec_loss     0.00204
    smooth_loss  0.00000
    s_bce_loss   0.70592
    total_loss   0.35499
[7] Smoothness penalty reacts to a zigzag trajectory...
    横向摆动轨迹的平滑惩罚 = 36.250
[8] Reward scorer sanity (碰撞必须被硬否)...
    straight hard=True, score=-100.000
    detour   hard=False, score=-0.525
[10] Selection strategies (reward 不是必须的)...
    reward            -> [0] 直行   score=   1.000
    prior             -> [1] 加速   score=   0.280
    learned           -> [0] 直行   score=   0.000
    veto_then_learned -> [0] 直行   score=   0.000  rejected=3/8
    none              -> [1] 加速   score=   0.280
[11] Stepwise Gaussian policy / truncated advantage math (v2 Eq5/Eq7/Eq10)...
    stepwise log_prob vs torch.distributions: max|diff| = 4.88e-04
    截断优势: [[-1.0, 0.9999977350234985], [0.0, 0.9999979734420776]]
    端到端 RL 反传: head.out grad = 740.821960, head.traj_in grad = 1.314605
[12] 2D anchors + truncated diffusion schedule + DDIM η behavior (8s @ 2Hz)...
    alpha_bar: [1.0000 -> 0.8168], T_total=20, T_trunc=4
    DDIM: η=0 确定性 ✓  η=1 随机探索 ✓
ALL TESTS PASSED [OK]
```

### 14.3 断言设计原则

1. **只断言"必须成立"的性质**，不断言具体数值。比如 `log_prob` 与
   `torch.distributions` 的差 < 1e-3（而不是等于某个数）。
2. **每个 bug 都补一条断言**。目前 12 节里有 5 条是从真实 bug 反推出来的
   （smooth 常数、碰撞全 −100、TTC 误报、detach 梯度、零初始化预热）。
3. **测试要能在 30 秒内跑完**，否则没人会跑。

---

## 15 数据

> **配套讲解材料**（`doc/`）：nuScenes（看清世界）与 nuPlan（开好车）的概念、对比、
> 真实数据逐帧查看器。两个版本内容一致：
> - `doc/nuScenes与nuPlan快速理解.html` —— 动画版，演示时打开，单文件离线可开
> - `doc/nuScenes与nuPlan快速理解.md` —— 文字讲稿，照着讲或摘段落都方便
>
> 说明见 `doc/README.md`。其中「和本模块的关系」一节解释了为什么我们只用了
> nuPlan mini 的极小一部分（自车行驶帧仅约 7%），可直接接到 §15.4。

### 15.1 血缘：从下载包到 `cache_path`

`cache_path = 'data/nuplan_samples'` 是**本地生成的中间产物**，不是原始数据。
仓库里入库了一份 3,000 窗口的副本（55.1 MB，见 §15.2）用于直接训练；要更大规模
（全量 4,738 窗口，或换筛选参数）仍需自己从 `.db` 重建。完整血缘四层，体积为当前实测：

```
① 官方下载包                        data/nuplan/download/          10.0 GB
     nuplan-v1.1_mini.zip                         8,154 MB
     nuplan-maps-v1.0.zip                           927 MB
     nuplan-v1.1_mini.zip.part*                     191 MB   （分片残留）
                  │ 解压
                  ▼
② 原始素材（代码真正读的）           data/nuplan/raw/               9.7 GB
     data/cache/mini/*.db                45 个    8.4 GB   SQLite
     maps/<area>/map.gpkg                 4 个    1.3 GB   sg-one-north /
                                                            us-ma-boston /
                                                            us-nv-las-vegas-strip /
                                                            us-pa-pittsburgh-hazelwood
                  │ python data/nuplan/nuplan_dataset.py
                  ▼
③ 窗口缓存                          data/nuplan_samples        55.1 MB
     3,000 条窗口，11 个键/样本，无元数据
     ← 已入库（唯一入库的 nuplan 缓存，见 §15.2）；全量 4,738 窗口留在本地
                  │ PlanningWindowDataset(cache_path, split=...)
                  ▼
④ 训练 batch                        agents [4,32,4,10] …
```

路径常量写死在 `data/nuplan/nuplan_dataset.py:44`：

```python
DB_DIR   = data/nuplan/raw/data/cache/mini     # 只读这里
MAP_ROOT = data/nuplan/raw/maps
```

**注意 `download/` 完全不被代码读取**，且其中 5 个 `.db` 是 `raw/` 的同名副本。
删掉整个 `download/` 不影响任何代码路径，可回收 10 GB。

### 15.2 `data/` 下入库的文件

| 文件 | 作用 |
|---|---|
| `data/loaders.py` | 数据源工厂：`mock` / `ngsim` / `nuplan` 三选一 |
| `data/mock_dataset.py` | 合成数据（冒烟与无数据调试，按感知契约生成，无缓存文件） |
| `data/ngsim_dataset.py` | NGSIM 真实轨迹 → 契约样本（`--raw` / `--out` / `--num_samples`） |
| `data/nuplan/nuplan_dataset.py` | nuPlan 窗口缓存构建 + `Dataset` |
| `data/nuplan_samples` | **3,000 窗口缓存（55.1 MB，入库）** |
| `data/ngsim_samples_200.pt` | **200 窗口缓存（2.67 MB，入库）** |

原始载荷仍然全部 gitignore（`data/nuplan/download/`、`data/nuplan/raw/`、
`data/ngsim/*.txt`），但这两份**成品缓存例外入库**，目的是 clone 下来不改任何路径
就能直接训练 / 评估。

| | `nuplan_samples/` | `ngsim_samples_200.pt` |
|---|---|---|
| 形态 | **目录，6 个分片 × 500 窗口** | 单文件 |
| 体积 | 55,066,177 B（52.5 MiB，单片 8.7 MiB） | 2,796,802 B（2.67 MiB） |
| 窗口数 | 3,000 | 200 |
| 覆盖 | 45 个 `.db` 全覆盖，窗口间隔 0.5 s | NGSIM US-101 单段高速 |
| 字段数 | 11（含 `agent_future`） | 10（**无 `agent_future`**） |
| 来源 | nuPlan mini，全量可切 4,738 的等距子集 | NGSIM US-101 高速段 |
| 重建 | `python data/nuplan/nuplan_dataset.py --num_samples 6000 --per_db 300 --stride 10` | `python data/ngsim_dataset.py --raw … --num_samples 200` |

**为什么要拆成目录**：远端仓库的 pre-receive hook 限制单文件 10 MiB，55 MB 的单文件
push 会被直接拒（提示用 Git LFS，但本机没装 LFS）。所以缓存拆成
`part-00.pt … part-05.pt`，`cache_path` 指向**目录**：

```python
cache_path = 'data/nuplan_samples'   # 目录：按文件名排序读其中的 *.pt 再拼接
```

`models/mmengine_api.py:load_cache()` 同时支持单文件和目录，`preflight` 会打印
「6 个分片」。建库脚本也直接支持：`--shard 500`（默认值）就把输出写成目录形态。

> `data/nuplan_samples_full.pt`（4,738 窗口 / 82.8 MB）是本机全量，被 `.gitignore`
> 忽略，不入库；要用它训练只需把 `cache_path` 指过去。

> NGSIM 缓存没有 `agent_future`（他车未来真值）。`reward/context.py:56` 用
> `batch.get("agent_future")` 做兜底：缺失时障碍物按静态框处理（与旧行为等价），
> TTC / 碰撞判定会比 nuPlan 缓存更保守。训练本身不受影响。

`.gitignore` 里的例外写法（必须放在 `data/*.pt` 与 `*.pt` 之后，否则会被重新排除）：

```gitignore
!data/nuplan_samples/
!data/nuplan_samples/*.pt
!data/ngsim_samples_200.pt
```

### 15.3 从 `.db` 抽窗口（内部机制）

一个窗口需要 10 秒上下文（4 帧历史 + 16 帧未来，按 0.5 s 抽样 → 200 帧连续序列）。

**① `load_log()`（`:211`）读 4 张表**

| 表 | 取什么 | 用途 |
|---|---|---|
| `log` | `location`, `map_version` | 定位 `maps/<map_version>/map.gpkg` |
| `ego_pose` | `timestamp, x, y, qw..qz, vx, vy, acceleration_x, angular_rate_z` | 自车位姿（四元数 → yaw） |
| `lidar_pc` | `token, timestamp, ego_pose_token` | 帧序列，**按 timestamp 去重**（每帧挂 2 条 lidar） |
| `lidar_box` | `x, y, length, width, yaw, vx, vy, confidence` | 每帧的目标框 |

**② 帧率必须实测，不能写死**

```python
dt_frame = median(diff(timestamps))    # 实测 0.05 s → 20 Hz
step     = round(traj_dt / dt_frame)   # 0.5 / 0.05 = 10 帧
```

nuPlan 的 `lidar_pc` 是 **20 Hz**。早期按 10 Hz 写死 `STEP=5`，导致 8 s 窗口实际只有
4 s、GT 首点只有 `v·dt` 的一半，所有时域指标失真。代码留了自检：`print_stats` 会打印
`GT 首点/(v·dt)` 的中位数，应接近 1.0。

**③ `make_window()`（`:271`）产出一条样本**

| 字段 | 来源 | 做法 |
|---|---|---|
| `gt_traj [16,4]` | 自车未来位姿 | 每 10 帧取 1 点、取 16 点，世界坐标 → 锚点自车系 |
| `ego [11]` | 锚点帧 `ego_pose` | 纵向速度、加速度、横摆角速度、转角 |
| `agents [32,4,10]` | 前 40 帧 `lidar_box` | 当前帧在范围内、按距离排序取前 32 个 track |
| `agent_future [32,16,2]` | 未来 16 帧 `lidar_box` | 给 reward 的 TTC/碰撞用 |
| `agent_boxes [32,5]` | 当前帧 | `(x, y, l, w, yaw)` |
| `map_lines [20,8,6]` / `lane_pts [20,8,2]` | **`map.gpkg`（不在 db 里）** | 读 `baseline_paths`，转自车系、按走廊筛选、重采样 20×8 |
| `navi [8,3]` | 地图 + 自车所在车道 | 沿车道弧长等距取 8 点，末端切线外延 |
| `speed_limit` | 地图 | 标量 |

地图解析结果进进程内 `_MAP_CACHE`（`:147`），同一区域只解析一次；`--no_map` 可跳过。

**④ `prepare_nuplan_samples()`（`:575`）采样与四道过滤**

```python
for db in db_paths:
    if len(samples) >= num_samples: break              # ← 总量够了就提前停
    log = load_log(db)
    # 锚点按网格均匀铺满整条 log：stride 默认自动 = 跨度 // (per_db*2)
    grid = arange(lo + rng.randint(0, stride), hi, stride)
    for idx in grid:
        if abs(v_body) >= min_ego_speed: cand_idx.append(idx)   # 静止帧丢掉
    for idx in cand_idx:
        s = make_window(log, idx, cfg)                 # 越界 / GT 出界返回 None
        if n_moving_agents(s) < min_moving_agents: continue
        samples.append(s)
        if got >= per_db: break                        # 每个 db 最多 per_db 个
```

> 早期版本是"每个 db 随机抽 400 个候选"，`per_db` 大于 13 就吃不满，
> 且不同 db 的覆盖密度不均。现在按网格铺满整条 log（随机相位），
> `per_db` 可以开到几百。

| CLI 参数 | 默认 | 作用 |
|---|---|---|
| `--num_samples` | 200 | 总量上限 |
| `--per_db` | 5 | 每个 log 最多出几个窗口 |
| `--limit_db` | 0 | 只用前 N 个 db（调试） |
| `--seed` | 0 | 网格相位种子 |
| `--stride` | 0（自动） | 相邻锚点最小帧间隔。自动值 = 跨度 ÷ (per_db×2)；建议 ≥20 帧（1 s），太小会切出高度重叠的窗口 |
| `--min_ego_speed` | 3.0 | 自车低于此速度丢（nuPlan 头尾大量静止） |
| `--min_moving_agents` | 2 | 8 s 位移 > 5 m 的目标少于 2 个丢 |
| `--no_map` | False | 不读地图（`map_mask` 全 False） |
| `--stats` | False | 只打印已有缓存统计，不重建 |

### 15.4 现有缓存的实际规模

45 个 `.db` 的实测统计（`SELECT COUNT(*)` + 时间戳跨度）：

| 项 | 数量 |
|---|---|
| `lidar_pc` 帧数 | 352,189 帧 |
| 帧率 | 20.02 Hz（实测，非标称） |
| 总时长 | 293 分钟 = 4.89 小时 |
| `lidar_box` 标注 | 33,777,851 个（每帧 95.9 个） |
| `track` 轨迹 | 156,890 条 |
| `scene` 场景段 | 924 段（平均 19 秒/段） |
| **自车真正在行驶的帧** | **约 7%（实测：随机 db 里 984 个候选只有 71 个 v>3 m/s）** |
| 入库缓存 | 3,000 个窗口（占全量可切上限的 63%） |
| 本地全量 | 4,738 个窗口（`--stride 10` 切满） |

**决定窗口数的不是帧数，是「自车在行驶」的帧数。** nuPlan mini 的日志大段停车，
按 0.5 s 间隔能切出的上限就是约 4,700 个——再密就只是同一段路逐帧重复：

```
352,189 帧                        总帧数
  × 约 7% 自车 v>3 m/s            ≈ 24,600 帧可用锚点
  ÷ 10 帧间隔（0.5 s）            ≈ 2,460 ...（实测 4,738，说明部分 log 行驶占比更高）
```

每 epoch 步数（batch 4，val_ratio 0.15）：

| 缓存 | 训练窗口 | 每 epoch 步数 | 30 epoch 总步数 |
|---|---|---|---|
| 旧 200 窗口 | 170 | 43 | 1,290 |
| **入库 3,000 窗口** | 2,550 | **638** | 19,140 |
| 本地全量 4,738 | 4,027 | 1,007 | 30,210 |

单样本张量构成（实测 15,428 B）：

| 字段 | shape | 字节 |
|---|---|---|
| `agents` | `[32,4,10]` | 5,120 |
| `agent_future` | `[32,16,2]` | 4,096 |
| `map_lines` | `[20,8,6]` | 3,840 |
| `lane_pts` | `[20,8,2]` | 1,280 |
| `agent_boxes` | `[32,5]` | 640 |
| `gt_traj` | `[16,4]` | 256 |
| `navi` / `ego` / masks / `speed_limit` | — | 196 |

**每帧 95.9 个标注目标，但 `max_agents=32` 只取最近的 32 个——约 2/3 标注被丢弃。**
城市路口场景里远处目标会影响交互判断，这个上限偏低。

### 15.5 训练时怎么读

```python
# models/mmengine_api.py:88
samples = torch.load(cache_path, map_location="cpu", weights_only=False)   # 整份反序列化
idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))     # 切 train/val
self.samples = [samples[i] for i in order]                                 # 引用切片
```

**缓存是一次性全量读进内存**，之后 `__getitem__` 只是从 Python list 取 dict，
**没有 transform / augmentation / 归一化**（归一化在模型内做，几何计算在建缓存时
就完成了）。所以 `data_time` 只有 0.0004~0.0012 s/iter，占单步总耗时（0.8~1.1 s）的 0.1%。

内存实测（`K32GetProcessMemoryInfo`）：

| 情形 | 缓存 | RSS 增量 |
|---|---|---|
| `torch.load`（当前写法） | 200 窗口 / 3.5 MB | +7.2 MB（裸字节 2.9 MB → 2.4× 对象开销） |
| `torch.load`（当前写法） | **3,000 窗口 / 55.1 MB** | **+92.8 MB** |
| `torch.load(..., mmap=True)` | 3,000 窗口 / 55.1 MB | 基本不增（按需分页） |

按此比例外推：20,000 窗口 ≈ 620 MB、100,000 ≈ **3.1 GB**，而
`train` 与 `val` 是**两个独立实例各自 load 一次同一文件**——实际是两倍。
再往上扩必须先解决这一点（`mmap=True` 或分片 + 索引）。

其余读取细节：

| 项 | 现状 | 影响 |
|---|---|---|
| `collate_fn` | 显式 `default_collate` | MMEngine 对非 `BaseDataset` 默认 `pseudo_collate` 返回 list；也因此**样本 dict 里不能有字符串** |
| `num_workers` | 0 | 样本已在内存，worker 只增加进程开销；Windows 上避免 spawn 问题 |
| `drop_last` | False | 2,550÷4=637.5，第 638 步只装 2 个样本，`grad_norm` 略抖 |
| 形状 | 缓存里焊死 | 改 `max_agents` / `traj_len` / 地图点数**必须重建缓存** |
| 评测 | `tools/eval_mmengine.py:52` 复用同一个类 | `--split val/train/all` |

### 15.6 已知问题

| # | 问题 | 后果 |
|---|---|---|
| D1 | 切分是**窗口级随机**，不认 log | 3,000 窗口来自 45 个 log，每个 log 的窗口几乎必然同时出现在 train/val，验证集是"同一条路 ±0.5 秒"，指标**明显偏乐观** |
| D2 | 缓存**无元数据** | 不知道哪个 db、哪帧、什么参数、哪个地图版本 → 不可追溯、不可复现、不可增量 |
| D3 | `download/` 冗余 | 10 GB 可回收 |
| D4 | 无 `drop_last` | 最后一步 batch=2 |
| D5 | 32 个目标槽位 | 丢弃约 2/3 标注 |
| D6 | 全量常驻内存 | 10 万窗口需 3.1 GB × 2 |

窗口数一多，D1 就从"轻微"变成"致命"：200 窗口时 40 个 log 只覆盖 22 个，
现在 45 个 log 全覆盖，train/val 之间必然共享场景。**扩数据之后如果不做按 log 分组，
验证指标会虚高得更厉害。**

D1/D2 的修法：给 `prepare_nuplan_samples` 加 manifest（样本级 + 构建级元数据，
至少记 `db 名 / 锚点帧号 / 地图版本 / 构建参数`），划分改成按 log 分组；
再做分片以支撑 10 万级窗口。

### 15.7 NGSIM（已内置）

NGSIM US-101 研究段（美国洛杉矶好莱坞高速，2005-06-15，10 Hz，约 16 分钟，167 MB），
匿名公开可下载（CC BY-SA）。

**仓库已入库 200 窗口的成品缓存 `data/ngsim_samples_200.pt`（2.67 MB，见 §15.2）**，
不需要那份 167 MB 的 txt 就能直接用真实轨迹训练：

```bash
# 直接用入库的缓存训练 Stage A（MMEngine 只认 cache_path，换路径即切数据源）
python train_mmengine.py configs_mmengine/sft_9m_nuplan.py --cfg-options train_dataloader.dataset.cache_path=data/ngsim_samples_200.pt val_dataloader.dataset.cache_path=data/ngsim_samples_200.pt
```

要从原始 txt 重建（需要先下载 `data/ngsim/us101-0750am-0805am.txt`）：

```bash
python data/ngsim_dataset.py --raw data/ngsim/us101-0750am-0805am.txt --out data/ngsim_samples_200.pt --num_samples 200
```

**为什么用 NGSIM**：无需注册授权、直接下载、轨迹真实（含真实交通流/换道/跟驰）。
局限：仅高速直线段，无红绿灯/路口/地图几何语义；限速 65 mph 下 8 s 可走 240 m，
我们的 8 条锚点（最高 14 m/s 直行）只覆盖低速工况，直接用它做 RL 会有大量硬否决——
Stage A 预训练（学真实轨迹分布）是当前推荐用法。

### 15.8 nuPlan / 候选数据集

| 数据集 | 场景 | 体量 | 获取 | 备注 |
|---|---|---|---|---|
| nuPlan | 城市/路口/多种路权，含地图+信号灯 | mini 数 GB，全量 ~80GB | nuScenes 官网注册 → 申请 nuPlan 授权（表单，数天） | 与 DiffusionDrive 论文同源 |
| NAVSIM | nuPlan 规控子集（预测+规划） | ~2GB | 官网申请（需 nuPlan 授权） | 官方 API 直接给 ego future/routing，转换最省事 |
| Waymo Motion | 城市/高速 | 数 GB/split | 注册 + 审核 | 预测格式，需自行补地图语义 |
| Argoverse 2 | 城市轨迹预测 | ~2GB/split | 注册即下 | 轻量，含 HD map |
| INTERACTION | 路口交互 | ~2GB | 官网填表 | CSV 简单，交互场景多 |

拿到上述任一授权数据后，按 `data/ngsim_dataset.py` 的模式写一个转换脚本，产出与
`mock_dataset.__getitem__` 同构的 `list[dict]` 缓存即可接入训练——MMEngine 侧只认
`cache_path`，不需要改模型代码。

---

## 16 与感知模块的接口

本目录**不训练、不包含任何感知网络**。上游只需保证以下字段：

| 字段 | shape | 含义 |
|---|---|---|
| `agents` | `[B, N, T_hist, 10]` | 跟踪框序列 + 速度 + yaw + 尺寸 + 类别 + 置信度 |
| `map_lines` | `[B, L, P, 6]` | 车道中心线/边界 polyline + 类型 + 限速 |
| `navi` | `[B, K, 3]` | 路由采样点 + 剩余距离 |
| `ego` | `[B, 11]` | 自车速度/加速度/横摆角速度/转角 + 历史 |
| `bev_feat` | `[B, C, H, W]`，可选 | 上游已融合的 BEV 特征（`use_bev=True` 时启用） |

若上游直接给融合好的 BEV 特征图，把 `use_bev` 打开即可，其余结构不变。
各维度语义见 §4.2——**接真实数据前必须先确认地图方向的 sin/cos 约定**（这是最容易
接错的一处）。

---

## 17 已知限制与后续工作

### 17.1 已知限制

| # | 限制 | 影响 | 优先级 |
|---|---|---|---|
| L1 | 主要在 mock 数据上验证 | 指标不能代表真实性能 | 高 |
| L2 | 无闭环评测 | 离线 L2 好 ≠ 实车安全 | 高 |
| L3 | 只报单模 L2 | 多模态能力无法度量 | 高 |
| L4 | `heading` 项用路由方向近似 | 无地图时航向项失效 | 中 |
| L5 | `goal` 项长路由上失效 | 默认关闭，短程场景才能用 | 中 |
| L6 | 无闭环状态管理（`reset_tracking` 只是占位） | 逐帧独立，轨迹可能抖动 | 中 |
| L7 | 策略优化无正收益 | 规则偏好无法压进模型 | 低 |
| L8 | NPU 未实测 | 延迟与精度均未知 | 高 |
| L9 | `ego` 11 维布局未定稿 | 接真实数据前必须确定 | 高 |

### 17.2 后续工作

| # | 任务 | 依赖 | 预估 | 优先级 |
|---|---|---|---|---|
| T1 | 接入真实数据集与 loader | 数据采集 | 8 人日 | P0 |
| T2 | `eval/` 的 minADE / minFDE / MissRate | T1 | 5 人日 | P0 |
| T3 | NPU 算子兼容 + bf16 + OM 导出实测 | 模型冻结 | 15 人日 | P0 |
| T4 | 闭环回放框架与状态管理 | 仿真器 | 18 人日 | P1 |
| T5 | 补齐 `heading` 的最近车道航向 | 地图格式确定 | 3 人日 | P1 |
| T6 | 策略优化在真实数据上重测 | T1 + T2 | 5 人日 | P2 |
| T7 | 数据规范 / 标签体系 / 部署约束文档 | — | 4 人日 | P2 |
| T8 | adapter 压缩（换 MLP，省约 60 万参数） | T3 | 4 人日 | P3 |

**关键路径**：T1 → T3，共 **23 人日**（单人约 5 周，含评审与联调缓冲按 8 周排）。
T4 可与 T3 并行，但**闭环指标口径必须在模型冻结前定下来**，否则会出现"离线 L2 达标、
闭环仍然撞"的分歧。

---

## 18 附录：配置项全表 / 术语 / 变更记录

### 18.1 配置项全表

以 `core/config.py` 的 dataclass 为准。`get_config()` 返回一个聚合对象 `Config`，
五个配置类挂在它下面：

```python
from core.config import get_config, Config

cfg = get_config()          # -> Config(model=..., train=..., infer=..., reward=..., grpo=...)
cfg.model.d_model           # 256
cfg.infer.select_mode       # 'veto_then_learned'
cfg.train.w_rec             # 1.0
cfg.grpo.r_per_anchor       # 4
```

`ModelConfig` / `TrainConfig` / `InferConfig` / `RewardConfig` / `GRPOConfig` 都是纯
`@dataclass`，默认值就是下面的表；改配置不需要动这些类，`configs_mmengine/` 里的
dict 配置和 `--cfg-options` 会覆盖。**`core/config.py` 不依赖任何内部模块**，是依赖图上的
叶子，因此 `data/`、`models/`、`tools/` 都可以直接引用它。

**`ModelConfig` — 通用与深度（决定参数量）**

| 键 | 默认 | 说明 |
|---|---|---|
| `d_model` | 256 | 隐层维度（100 M 预置 768） |
| `n_heads` | 8 | 注意力头数（`head_dim = d_model / n_heads`，默认 32；100 M 为 12 头 / 64） |
| `ffn_ratio` | 4 | FFN 扩张比 |
| `dropout` | 0.0 | 通用 dropout（默认关闭） |
| `agent_layers` | 1 | agent 时序自注意力块数 |
| `map_layers` | 1 | 地图 polyline 内自注意力块数 |
| `navi_layers` | 0 | 导航序列自注意力块数（0 = 纯投影） |
| `fusion_layers` | 4 | 场景融合 self-attn 层数（100 M 预置 3） |
| `head_layers` | 2 | 去噪块数（每块 = waypoint 自注意力 + 场景交叉注意力 + FFN；100 M 预置 4） |
| `selector_layers` | 1 | 选择器交叉注意力块数 |
| `t_emb_dim` | 64 | 扩散步 Fourier 嵌入维度 |

**`ModelConfig` — 输入契约**

| 键 | 默认 | 说明 |
|---|---|---|
| `agent_feat_dim` / `agent_hist` | 10 / 4 | 目标特征维度 / 历史帧数 |
| `map_point_dim` / `map_points` | 6 / 8 | 地图点维度 / 每条线采样点数 |
| `navi_dim` / `navi_points` | 3 / 8 | 路由点维度 / 采样点数 |
| `ego_dim` | 11 | 自车特征维度 |
| `max_agents` / `max_map_lines` | 32 / 20 | token 上限 |
| `use_bev` / `bev_in_channels` / `bev_grid` | False / 64 / 24 | BEV 分支 |
| `modality_dropout_p` | 0.1 | 模态丢弃概率 |

**`ModelConfig` — 轨迹与截断扩散**

| 键 | 默认 | 说明 |
|---|---|---|
| `traj_len` / `traj_dt` | 16 / 0.5 | 轨迹点数（8 s @ 2 Hz） |
| `traj_dim` | **2** | 只预测 `(x, y)`，航向由差分反算 |
| `traj_scale` | 50.0 | 位置归一化尺度 |
| `num_anchors` | 8 | 锚点数量 = 候选数量 |
| `T_total` | 20 | 完整扩散步数（只跑前 `T_trunc` 步） |
| `trunc_tau` | 0.2 | 截断点：`T_trunc = ceil(0.2 × 20) = 4` |
| `score_topk` | 3 | 选择器只看 top-k 候选 |

**`TrainConfig`**

| 键 | 默认 | 说明 |
|---|---|---|
| `lr` / `weight_decay` | 2e-4 / 0.01 | AdamW |
| `epochs` / `batch_size` | 10 / 4 | 训练轮数 / 批大小 |
| `grad_clip` / `warmup_iters` | 1.0 / 200 | 梯度裁剪 / 线性 warmup |
| `w_rec` / `w_smooth` / `w_s` | 1.0 / 0.1 / 0.5 | 重建 / 平滑 / 意图 BCE 权重 |
| `comfort_lat_acc` / `comfort_jerk` | 2.5 / 5.0 | 舒适性阈值（m/s², m/s³） |

**`InferConfig`**

| 键 | 默认 | 说明 |
|---|---|---|
| `num_steps` | 2 | DDIM 步数（导出时须固定） |
| `eta_train` / `eta_eval` | 1.0 / 0.0 | 训练随机 / 推理确定性 |
| `num_modes` | 8 | 候选数量 |
| `select_mode` | `veto_then_learned` | `reward` / `prior` / `learned` / `veto_then_learned` / `none` |

**`RewardConfig`**

| 键 | 默认 | 说明 |
|---|---|---|
| `spec_path` | None | toml / json 覆盖文件 |
| `spec_overrides` | `{}` | 代码内覆盖字典 |

分项默认值见 `reward/defaults.py` 与 §10.2 的表。

**`GRPOConfig`**

| 键 | 默认 | 说明 |
|---|---|---|
| `enabled` | False | 总开关 |
| `r_per_anchor` | 4 | 每个锚点采几条（组大小） |
| `lr` | 1e-5 | 建议 1e-5 ~ 3e-5 |
| `step_gamma` | 0.9 | 去噪链折扣 |
| `il_coef` | 0.15 | IL 项权重 |
| `trunc_floor` | −1.0 | 截断优势下限 |
| `veto_reward` | −1.0 | 硬否决样本的塑形奖励 |
| `reward_scale` | 3.0 | tanh 压缩尺度 |
| `normalize_logp` | True | 按维度平均 |
| `max_steps` | 500 | 上限 |

### 18.2 术语表

| 术语 | 英文 | 含义 |
|---|---|---|
| 截断扩散 | Truncated Diffusion | 从 `T_trunc` 而非 `T_total` 起步的去噪过程 |
| 锚点 | Anchor | 预定义的物理可行参考轨迹，作为扩散起点 |
| 候选 / 模式 | Candidate / Mode | 一条去噪后的完整轨迹 |
| 硬否决 | Hard Veto | 规则判定不可行，直接给极低分 |
| 意图分数 | Intent Score `s_k` | `score_head` 输出的每模态可行性分数 |
| fine scorer | Fine Scorer | `SimpleSelector` 里给整条候选打细分的头 |
| 组内优势 | Group-relative Advantage | GRPO 中 `(r−mean)/std` 归一化后的回报 |
| 逐步高斯策略 | Stepwise Gaussian Policy | 把 DDIM 每步后验当高斯、逐级累乘得到 log π |
| 模态丢弃 | Modality Dropout | 训练时整段屏蔽一路输入，模拟传感器失效 |
| 闭环 | Closed Loop | 轨迹执行后状态反馈回规划器 |
| minADE / minFDE | Minimum ADE / FDE | 多模态候选中与 GT 最接近那条的平均/终点位移误差 |

### 18.3 变更记录

| 版本 | 变更 |
|---|---|
| v0.1 | 初版：架构、生成模型、reward、训练流程 |
| v0.2 | 对齐 nuPlan 8 s @ 2 Hz（T 从 10 改 16） |
| v0.3 | reward 扩到 16 项 + 三级配置合并；新增 5 种决策模式 |
| v0.4 | 修正变道锚点航向（由路径差分反推）；修正 `smooth` 损失的计算对象 |
| v0.5 | 新增策略优化（GRPO / AWR）；修复采样未 detach 导致梯度恒为 0 |
| v0.6 | 借鉴 PnP：IL+RL+KL 三项混合、优势截断、无 ratio 的 REINFORCE、锚点内分组 |
| v0.7 | **撤回 v0.5 的"+2.37 稳定正收益"结论**（换 checkpoint 后不复现），改为多轮重跑口径 |
| v0.8 | 补设计决策总览、逐层 shape、参数量手算、延迟分解、实测运行日志 |
| v0.9 | 主干改为截断扩散：`flow` → `TruncDiffusionHead`、`traj_dim` 4 → 2、新增 `SimpleSelector` 与 `score_head`；层数全部可配；新增 MMEngine 训练入口；规模从 8.87 M 可扩到 **100.55 M** |
| v1.0 | **v1 流匹配实现与手写循环入口（`flow_head.py` / `train.py` / `train_grpo.py`）已删除**，训练只保留 MMEngine 一条路径；设计文档并入本 README，按当前结构重排 |

---

**参考资料**

- DiffusionDrive（v1）：截断扩散 + 语义锚点 + 2 步 DDIM
- DiffusionDriveV2：去噪链即策略 + 锚点内 GRPO + 截断优势 + 两阶段选择器
- PnP（rl_traj）：IL + RL + KL 三项混合、优势截断、σ 退火、同分布分组
