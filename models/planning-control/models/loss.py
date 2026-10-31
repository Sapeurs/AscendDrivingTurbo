"""损失函数（截断扩散版，v1 Eq4 / v2 落地）。

训练目标（Stage A，截断扩散 IL）：
    rec    : SmoothL1(Δ_θ(τ_t, t, z, a_k), τ_gt − a_k)   # predict-offset 重建
    smooth : 干净轨迹 x0_pred 的加速度/加加速度惩罚（抑制锯齿）
    s_bce  : 意图分数 BCE（正模态 = GT 最近锚点，v1 Eq4；撑开多模态）

平滑惩罚输入为米制坐标（[B, ..., T, 2] 或 [B, ..., T, 4] 均可，取前两维）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def smoothness_penalty(traj_m, dt: float, acc_thr: float = 2.5, jerk_thr: float = 5.0):
    """轨迹平滑性惩罚（输入为米制坐标，2D 或 4D 均可）。"""
    pos = traj_m[..., :2]
    if pos.shape[-2] < 3:
        return pos.new_zeros(())
    v = (pos[..., 1:, :] - pos[..., :-1, :]) / dt
    a = (v[..., 1:, :] - v[..., :-1, :]) / dt
    acc_pen = F.relu(a.abs() - acc_thr).mean()
    if a.shape[-2] >= 2:
        j = (a[..., 1:, :] - a[..., :-1, :]) / dt
        jerk_pen = F.relu(j.abs() - jerk_thr).mean()
    else:
        jerk_pen = pos.new_zeros(())
    return acc_pen + jerk_pen


class DiffusionV2Loss(nn.Module):
    """截断扩散 IL 损失：rec + smooth + intent-BCE（v1 Eq4 的落地组合）。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tc = cfg.train
        self.dt = getattr(cfg.model, "traj_dt", 0.5)

    def forward(
        self,
        offset_pred,          # [B, T, 2] Δ_θ（相对锚点）
        offset_target,        # [B, T, 2] τ_gt − a_k
        x0_pred_norm,         # [B, T, 2] 干净轨迹 a_k + Δ（归一化，用于 smooth）
        s_logits,             # [B, M] 意图分数 logits
        s_label,              # [B, M] float one-hot（正模态 = GT 最近锚点）
        traj_scale: float = 1.0,
    ):
        losses = {}

        losses["rec_loss"] = F.smooth_l1_loss(offset_pred, offset_target)
        losses["smooth_loss"] = smoothness_penalty(
            x0_pred_norm * traj_scale,
            self.dt,
            self.tc.comfort_lat_acc,
            self.tc.comfort_jerk,
        )
        losses["s_bce_loss"] = F.binary_cross_entropy_with_logits(s_logits, s_label)

        total = (
            self.tc.w_rec * losses["rec_loss"]
            + self.tc.w_smooth * losses["smooth_loss"]
            + self.tc.w_s * losses["s_bce_loss"]
        )
        losses["total_loss"] = total
        return losses
