"""Default configuration for the Planning & Control model (DiffusionDrive v1+v2 落地版).

设计前提：感知特征由上游感知模块提供（多相机 / 激光 / 高精地图），
本模型只负责「特征适配 -> Attention 融合 -> 截断扩散轨迹生成 -> 规则打分 + 学习式选择」。

轨迹表示：2D（x, y，归一化 / traj_scale），航向由相邻点差分反算（sin/cos 仅在
对外输出时补齐）。生成器为截断扩散（v1 Eq3 + predict-offset），训练为
截断扩散 IL（Stage A）+ 锚点内 GRPO / 截断优势（Stage B，v2），决策为
两阶段选择器 + 规则硬否决门禁（简化版 v2 §4.6）。

所有 shape 约定见 models/planning-control/OPENSPEC.md（待补）。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ModelConfig:
    """模型结构与输入契约。"""

    # ---- 通用 ----
    d_model: int = 256
    n_heads: int = 8
    dropout: float = 0.0
    ffn_ratio: int = 4

    # ---- 各子模块深度（全部可配：改这几个数即可在 9M ~ 100M 之间伸缩）----
    agent_layers: int = 1         # agent 时序自注意力块数
    map_layers: int = 1           # 地图 polyline 内自注意力块数
    navi_layers: int = 0          # 导航序列自注意力块数（0 = 纯投影）
    selector_layers: int = 1      # 选择器交叉注意力块数
    t_emb_dim: int = 64           # 扩散步 Fourier 嵌入维度（时间步 MLP 输入）

    # ---- 上游感知输入的维度（由感知模块保证，本目录只做适配）----
    agent_feat_dim: int = 10      # x,y,vx,vy,yaw,l,w,type_id_0,type_id_1,confidence
    agent_hist: int = 4           # 历史帧数
    map_point_dim: int = 6        # x,y,dir_sin,dir_cos,turn_id,limit_speed
    ego_dim: int = 11             # v,a,yaw_rate,steer + 历史 3 点 (x,y,yaw) * 2 ...
    navi_dim: int = 3             # 路由中心线采样点 (x,y,remain_distance)

    # ---- token 数量（固定 padding，避免 NPU 动态 shape 反复重编译）----
    max_agents: int = 32
    max_map_lines: int = 20
    map_points: int = 8
    navi_points: int = 8

    # ---- 可选：上游直接给融合好的 BEV 特征图 ----
    use_bev: bool = False
    bev_in_channels: int = 64
    bev_grid: int = 24            # 24x24 = 576 tokens

    # ---- 融合 ----
    fusion_layers: int = 4
    modality_dropout_p: float = 0.1   # 训练期整段丢弃一路模态的概率（0 关闭）

    # ---- 轨迹 / 截断扩散（对齐 nuPlan：8s 时域 @ 2Hz = 16 点）----
    traj_len: int = 16            # 16 点 @ 2Hz = 8s
    traj_dt: float = 0.5          # 采样间隔（秒）
    traj_dim: int = 2             # x, y（航向由差分反算；v2 乘性噪声 / offset 的前提）
    traj_scale: float = 50.0      # 米 -> 归一化尺度（8s 末点约 1.6）

    # ---- 截断扩散去噪器（简化版，v1 §3；设计说明见 README.md §6.3）----
    head_layers: int = 2          # 去噪器块数（每块 = waypoint 自注意力 + 场景交叉注意力 + FFN）
    T_total: int = 20             # 完整扩散步数（只用到前 T_trunc 步）
    trunc_tau: float = 0.2        # 截断点：T_trunc = ceil(tau * T_total) = 4
    num_anchors: int = 8          # 语义锚点：直行/加速/减速/左转/右转/左变道/右变道/跟车
    score_topk: int = 3           # fine scorer 只看 top-k 候选（简化选择器）


@dataclass
class TrainConfig:
    """训练超参（Stage A：截断扩散 IL）。"""

    lr: float = 2e-4
    weight_decay: float = 0.01
    epochs: int = 10
    batch_size: int = 4
    grad_clip: float = 1.0
    warmup_iters: int = 200

    # 损失权重（v2：rec / smooth / intent-BCE）
    w_rec: float = 1.0            # 重建损失（predict-offset 的 smooth_l1）
    w_smooth: float = 0.1         # 平滑正则（在干净 x0_pred 上差分）
    w_s: float = 0.5              # 意图分数 s_k BCE（撑开多模态，取代旧 anchor CE）

    # 舒适度阈值（m/s^2, m/s^3）
    comfort_lat_acc: float = 2.5
    comfort_jerk: float = 5.0


@dataclass
class InferConfig:
    """推理超参。DDIM 步数必须写死，保证 NPU 上可静态导出。"""

    num_steps: int = 2            # 推理 DDIM 步数（v1：2 步收敛；导出时固定）
    eta_train: float = 1.0        # 训练探索随机性（η=1 = DDPM 式随机去噪，v2 §4.3）
    eta_eval: float = 0.0         # 推理确定性（η=0 = 纯 DDIM）
    num_modes: int = 8            # 候选数量（与 num_anchors 一致）

    # 多候选的决策策略：
    #   reward           规则打分（安全项可硬否决，可解释；旧默认，消融基线）
    #   prior            意图分数 s_k（纯学习，零开销）
    #   learned          简化选择器 fine 分数（对标 v2 §4.6）
    #   veto_then_learned（默认）规则硬否决剔除后按 fine 排序（确定性安全兜底）
    #   none             不做选择，M 条全返回
    select_mode: str = "veto_then_learned"


@dataclass
class RewardConfig:
    """规则打分器配置入口。

    具体分项与权重不在这里写死，而是放在 `configs/reward_default.py`，
    并可在运行时用 .toml / .json 覆盖（见 reward/config.py）。
    推理期角色：硬否决门禁 + Stage C 离线教师（简化选择器标签来源）。
    """

    spec_path: Optional[str] = None
    spec_overrides: dict = field(default_factory=dict)


@dataclass
class GRPOConfig:
    """Stage B：锚点内 GRPO + 截断优势（v2 Eq7/8/10，可选，默认关闭）。

    v2 的 RL 建立在「逐步高斯乘积」之上（Eq5），需要先有 Stage A 的截断扩散
    生成器（README.md §11.2：终点单次高斯移植 v2 配件必然失败）。
    """

    enabled: bool = False
    r_per_anchor: int = 4         # 组大小：每个锚点采 R 条，组 = 锚点内 R 条（禁止跨意图比较）
    lr: float = 1e-5              # 建议 1e-5~3e-5；实测 ≥1e-4 崩
    step_gamma: float = 0.9       # 去噪步折扣 γ^{t-1}（v2 Eq7，越早的步权重越小）
    il_coef: float = 0.15         # IL 正则（v2 Eq9，防策略跑飞）
    trunc_floor: float = -1.0     # 截断优势：碰撞样本固定 -1（v2 Eq10）
    veto_reward: float = -1.0     # 硬否决样本的塑形奖励（shape_reward 用）
    reward_scale: float = 3.0     # tanh 压缩尺度
    normalize_logp: bool = True   # 按元素数平均，抑制 64 维求和带来的比值爆炸
    max_steps: int = 500


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)


def get_config() -> Config:
    return Config()
