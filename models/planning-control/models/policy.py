"""逐步高斯策略（v2 Eq5：去噪链即策略）——替代旧的终点单次高斯。

去噪链上的每一步都是条件高斯：
    π_θ(τ_{t-1} | τ_t, z, a_k) = N(τ_{t-1}; μ_θ(τ_t, t, z, a_k), η(1−α_t) I)   (v2 Eq5)

其中 μ_θ = a_k + Δ_θ（predict-offset，见 README.md §6.3），方差为标量 η(1−α_t)
（对角同方差，简化版；省略 [T,2] 全协方差的对角近似）。

REINFORCE 样本是 η=1 随机 DDIM 采样链上的 (τ_{t-1}, τ_t, t, t_prev, a_k)；
stepwise_log_prob 用「采样轨迹（detach）+ 重新前向 μ（带梯度）」计算：
    - τ_{t-1} 是采样结果（detach，样本本身不带梯度）
    - μ_θ 由当前网络重算（带梯度，策略参数从这里回传）
等价于 PPO 对均值参数化策略的估计做法。

v2 的逐步结构与旧终点高斯（policy.py 旧版 τ=μ+σ·ε）的关键差异：
    log π 在 T_trunc 步上求和（步折扣 γ^{t-1}），而不是一步到位——
    这就是「v2 配件必须挂在逐步结构上」的载体（见 README.md §11.2）。
"""

import math

import torch


def stepwise_log_prob(x_prev, x_t, t, t_prev, anchor, scene, scene_mask,
                      head, alpha_bar, eta=1.0, eps: float = 1e-6):
    """计算 π_θ(τ_{t-1}|τ_t) 的 log 概率（v2 Eq5 的对角同方差版）。

    Args:
        x_prev: [B, T, 2] 采样链上的 τ_{t-1}（detach，REINFORCE 样本）
        x_t: [B, T, 2] 采样链上的 τ_t（detach）
        t: [B] int 当前步（1..T_trunc）；t_prev: [B] int 上一步（0..t-1）
        anchor: [B, T, 2] 该样本的锚点（detach）
        scene: [B, S, D] 场景 token（detach，策略只动去噪器参数）
        scene_mask: [B, S] bool
        head: TruncDiffusionHead（重算 μ 时带梯度）
        alpha_bar: [T_total + 1]
        eta: 探索随机性（训练 η=1）
    Returns:
        logp: [B]（NLL 的对数，标量方差形式）
        mu: [B, T, 2] 策略均值（带梯度，供 IL 复用 / 诊断）
    """
    offset = head(x_t, t, anchor, scene, scene_mask)   # [B, T, 2]，带梯度
    mu = anchor + offset
    var = eta * (1.0 - alpha_bar.to(x_t.device)[t])    # [B]
    var = var.clamp_min(eps)

    diff = x_prev - mu                                 # [B, T, 2]
    # -0.5 * [D*T*log(2πσ²) + Σ (x−μ)²/σ²]，D*T = traj_len*2
    dim = diff.shape[-1] * diff.shape[-2]
    logp = (
        -0.5 * dim * torch.log(2.0 * math.pi * var)
        - 0.5 * (diff.square().sum(dim=(-1, -2)) / var)
    )
    return logp, mu


def stepwise_log_prob_ddim(x_prev, x_t, t, t_prev, anchor, scene, scene_mask,
                           head, alpha_bar, eta=1.0, eps: float = 1e-6):
    """与 solver.ddim_step 严格一致的逐步 log 概率。

    为什么需要它（实测根因）：
        旧实现按 v2 Eq5 写成 N(x_prev; a_k+Δ_θ, η(1−ᾱ_t))，但真正产生
        x_prev 的是 DDIM 随机步：

            ε̂     = (x_t − √ᾱ_t·x0)/√(1−ᾱ_t)
            σ²    = η²·(1−ᾱ_prev)/(1−ᾱ_t)·(1−ᾱ_t/ᾱ_prev)
            μ_DDIM = √ᾱ_prev·x0 + √(1−ᾱ_prev−σ²)·ε̂
            x_prev ~ N(μ_DDIM, σ²I)

        μ_DDIM 与 x0 差别很大（它还混了 ε̂、且被 √ᾱ_prev 缩放），
        σ² 也不是 η(1−ᾱ_t)。用旧式算似然，等于在错误的均值/方差上求梯度，
        REINFORCE 的更新方向与采样器不一致（实测：reward 单调变差）。

    这里把 x_prev 的分布按采样器原样写出，只对 x0（即 head 的输出）保留梯度。

    Returns:
        logp: [B]；mu: [B, T, 2]（带梯度的 DDIM 后验均值）
    """
    ab = alpha_bar.to(x_t.device)
    offset = head(x_t, t, anchor, scene, scene_mask)        # 带梯度
    x0 = anchor + offset

    ab_t = ab[t].clamp_min(eps)                             # [B]
    ab_prev = ab[t_prev].clamp_min(eps)

    sqrt_ab_t = torch.sqrt(ab_t).clamp_min(eps)
    sqrt_1m_ab_t = torch.sqrt((1.0 - ab_t).clamp_min(eps))
    eps_pred = (x_t - sqrt_ab_t[:, None, None] * x0) / sqrt_1m_ab_t[:, None, None]

    var = (eta * eta) * (1.0 - ab_prev) / (1.0 - ab_t).clamp_min(eps)
    var = var * (1.0 - ab_t / ab_prev)
    var = var.clamp_min(eps)                                # [B]

    coef_eps = torch.sqrt((1.0 - ab_prev - var).clamp_min(0.0))
    mu = (torch.sqrt(ab_prev)[:, None, None] * x0
          + coef_eps[:, None, None] * eps_pred)

    diff = x_prev - mu
    dim = diff.shape[-1] * diff.shape[-2]
    logp = (
        -0.5 * dim * torch.log(2.0 * math.pi * var)
        - 0.5 * (diff.square().sum(dim=(-1, -2)) / var)
    )
    return logp, mu
