"""截断扩散调度与 DDIM 求解器（v1 Eq3 / v2 §4.3 的落地版）+ 保留 Euler 作对照。

设计要点：
- 线性 beta 调度，预计算 alpha_bar [T_total + 1]（alpha_bar[0] = 1）。
- 截断：只走前 T_trunc = ceil(tau * T_total) 步（v1 的截断扩散日程）。
- DDIM 步（v2 §4.3）：eta=0 确定性（推理，与离线 eval 一致）；
  eta=1 等价 DDPM 随机去噪（训练探索）。中间 eta 为折中。
- 推理步数由 ddim_sample_steps 在编译期写死（NPU 导出友好，不动态变步）。

所有函数都是纯函数（无参数），shape 约定：
    alpha_bar: [T_total + 1] float
    x_t / x0_pred / x_prev: [B, T, 2]
    t / t_prev: int 索引（1..T_total / 0..T_total）
"""

import math

import torch


def euler_integrate(v_field, x0, cond, num_steps: int):
    """一阶 Euler 积分（仅作流匹配对照基线保留，默认路径不再使用）。"""
    assert num_steps >= 1
    x = x0
    dt = 1.0 / num_steps
    for k in range(num_steps):
        t = torch.full((x.shape[0],), k * dt, dtype=torch.float32, device=x.device)
        x = x + dt * v_field(x, t, cond)
    return x


# ---------------------------------------------------------------------- #
# 截断扩散调度
# ---------------------------------------------------------------------- #
def alpha_bar_schedule(T_total: int, beta_start: float = 1e-4, beta_end: float = 0.02):
    """线性 beta → alpha_bar，返回 [T_total + 1]，alpha_bar[0] = 1.0。"""
    betas = torch.linspace(beta_start, beta_end, T_total, dtype=torch.float32)
    alphas = 1.0 - betas
    ab = torch.cumprod(alphas, dim=0)
    return torch.cat([torch.ones(1, dtype=torch.float32), ab], dim=0)


def trunc_steps(T_total: int, tau: float) -> int:
    """截断步数 T_trunc = ceil(tau * T_total)，至少 1 步。"""
    return max(1, math.ceil(tau * T_total))


def forward_diffuse(anchor, t, alpha_bar):
    """前向加噪（v1 Eq3 简化版）：x_t = sqrt(ᾱ_t)·a + sqrt(1−ᾱ_t)·ε。

    Args:
        anchor: [B, T, 2] 锚点（归一化）
        t: [B] int，1..T_trunc
        alpha_bar: [T_total + 1]
    Returns:
        x_t: [B, T, 2]
    """
    ab = alpha_bar.to(anchor.device)[t]              # [B]
    noise = torch.randn_like(anchor)
    return torch.sqrt(ab)[:, None, None] * anchor + torch.sqrt(1.0 - ab)[:, None, None] * noise


# ---------------------------------------------------------------------- #
# DDIM 求解器
# ---------------------------------------------------------------------- #
def ddim_step(x_t, t, t_prev, x0_pred, alpha_bar, eta=0.0, generator=None):
    """单步 DDIM 更新（Song et al. 2020，v2 §4.3 的 η 语义）。

    从 x_t 预测的干净轨迹 x0_pred 出发，退火回 x_{t_prev}：
        ε_pred = (x_t − √ᾱ_t·x0) / √(1−ᾱ_t)
        σ²     = η² · (1−ᾱ_{t_prev})/(1−ᾱ_t) · (1 − ᾱ_t/ᾱ_{t_prev})
        x_prev = √ᾱ_{t_prev}·x0 + √(1−ᾱ_{t_prev}−σ²)·ε_pred + σ·ε

    eta=0 → σ=0，确定性（推理）；eta=1 → DDPM 式随机（训练探索）。
    """
    ab = alpha_bar.to(x_t.device)
    sqrt_ab_t = torch.sqrt(ab[t]).clamp_min(1e-6)
    eps_pred = (x_t - sqrt_ab_t * x0_pred) / torch.sqrt((1.0 - ab[t]).clamp_min(1e-6))

    ab_prev = ab[t_prev]
    var = eta * eta * (1.0 - ab_prev) / (1.0 - ab[t]).clamp_min(1e-6)
    var = var * (1.0 - ab[t] / ab_prev.clamp_min(1e-6))
    sigma = torch.sqrt(var.clamp_min(0.0))

    mean = torch.sqrt(ab_prev) * x0_pred
    denom = (1.0 - ab_prev - sigma * sigma).clamp_min(0.0)
    out = mean + torch.sqrt(denom) * eps_pred
    if eta > 0.0:
        if generator is not None:
            # torch<2.7 的 randn_like 不接受 generator，改用显式 shape 的 randn
            z = torch.randn(out.shape, generator=generator, device=out.device, dtype=out.dtype)
        else:
            z = torch.randn_like(out)
        out = out + sigma * z
    return out


def ddim_sample_steps(T_trunc: int, infer_steps: int):
    """推理步表（递减时间点序列，编译期写死）。

    infer_steps 次 DDIM 更新需要 infer_steps + 1 个时间点，末点为 0。
    例：T_trunc=4, infer_steps=2 → [4, 2, 0]。
    """
    if infer_steps <= 1:
        return [T_trunc, 0]
    ts = {T_trunc}
    for k in range(1, infer_steps):
        ts.add(max(1, math.ceil(T_trunc * (infer_steps - k) / infer_steps)))
    ts.add(0)
    return sorted(ts, reverse=True)
