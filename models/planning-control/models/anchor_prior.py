"""语义锚点库（Anchor Prior）——2D 版（v1 §3 GMM 先验的落地）。

截断扩散从「锚点高斯」出发：p(τ|z) = Σ_k s(a_k|z) · N(τ; a_k, Σ)（v1 Eq1/Eq2 简化版）。
锚点负责把 8 种驾驶意图放进生成器的起点，轨迹仅用 (x, y) 表示，
航向由相邻点差分反算（乘性噪声 / predict-offset 的物理前提，见 README.md §6.4）：

    0 直行   1 加速   2 减速   3 左转
    4 右转   5 左变道 6 右变道 7 跟车

训练时按 GT 最近的锚点做正模态监督（intent BCE，v1 Eq4），推理时每个锚点
各自生成一条候选，再由「规则硬否决 + 简化两阶段选择器」排序。
M=8 即覆盖主要驾驶意图，且 DDIM 2 步即可收敛（v1）。

坐标约定：自车坐标系，x 向前、y 向左，单位米；输出按 traj_scale 归一化。
"""

import math

import torch
import torch.nn as nn

# (名称, 初速 m/s, 横摆角速度 rad/s, 纵向加速度 m/s^2, 变道横向位移 m)
ANCHOR_SPECS = [
    ("直行", 10.0, 0.00, 0.0, 0.0),
    ("加速", 6.0, 0.00, 0.8, 0.0),
    ("减速", 10.0, 0.00, -1.0, 0.0),
    ("左转", 6.0, 0.20, 0.0, 0.0),     # 8s 转过约 1.6 rad ≈ 92°
    ("右转", 6.0, -0.20, 0.0, 0.0),
    ("左变道", 10.0, 0.00, 0.0, 3.5),
    ("右变道", 10.0, 0.00, 0.0, -3.5),
    ("跟车", 3.0, 0.00, 0.0, 0.0),
]

ANCHOR_NAMES = [name for name, *_ in ANCHOR_SPECS]


def _rollout(v0, yaw_rate, accel, lat_shift, traj_len, dt):
    """按恒定横摆角速度 / 纵向加速度前推，可选附加平滑的横向位移。

    Returns:
        pos [T, 2]
    """
    xs, ys = [], []
    x = y = yaw = 0.0
    v = v0
    for _ in range(traj_len):
        v = max(v + accel * dt, 0.0)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += yaw_rate * dt
        xs.append(x)
        ys.append(y)

    pos = torch.tensor([xs, ys], dtype=torch.float32).transpose(0, 1)   # [T,2]

    if abs(lat_shift) > 1e-6:
        s = torch.linspace(0.0, 1.0, traj_len)
        pos[:, 1] = pos[:, 1] + lat_shift * (3.0 * s**2 - 2.0 * s**3)   # smoothstep

    return pos


def build_default_anchors(traj_len: int = 16, dt: float = 0.5, scale: float = 50.0):
    """生成 8 条语义锚点，返回 [M, T, 2]（归一化后的 x, y，航向由差分反算）。"""
    anchors = []
    for _, v0, yaw_rate, accel, lat_shift in ANCHOR_SPECS:
        pos = _rollout(v0, yaw_rate, accel, lat_shift, traj_len, dt)
        traj = pos.clone()
        traj[:, 0] /= scale
        traj[:, 1] /= scale
        anchors.append(traj)
    return torch.stack(anchors, dim=0)  # [M, T, 2]


class AnchorPrior(nn.Module):
    """可学习的 2D 锚点先验（初始化用语义锚点，训练中微调）。"""

    def __init__(self, cfg):
        super().__init__()
        dt = getattr(cfg, "traj_dt", 0.5)
        init = build_default_anchors(cfg.traj_len, dt, cfg.traj_scale)
        assert init.shape[0] == cfg.num_anchors, (
            f"锚点数量不匹配：ANCHOR_SPECS 有 {init.shape[0]} 条，配置 num_anchors={cfg.num_anchors}"
        )
        self.register_buffer("anchors", init.clone())
        # 轻量残差，允许锚点在训练中微调，但不会跑飞
        self.residual = nn.Parameter(torch.zeros_like(init))

    def forward(self):
        return self.anchors + self.residual

    def nearest(self, gt_norm):
        """按 L2 距离选最近锚点（2D）。

        Args:
            gt_norm: [B, T, 2]
        Returns:
            idx: [B] long, x0: [B, T, 2]
        """
        anchors = self()                                  # [M, T, 2]
        dist = ((anchors.unsqueeze(0) - gt_norm.unsqueeze(1)) ** 2).mean(dim=(2, 3))
        idx = dist.argmin(dim=1)
        return idx, anchors[idx]
