"""GRPO（Group Relative Policy Optimization）在轨迹生成上的实现。

与 LLM 版 GRPO 的对应关系：
    LLM: 同一 prompt 采样 G 条回答 → 各自打分 → 组内标准化得优势 → PPO 裁剪目标
    这里: 同一场景生成 M 条候选轨迹 → reward 打分 → 组内标准化 → 同一个目标

差异与坑（都在下面代码里处理了）：

1. 优势尺度
   硬否决给的是 -100 这种极端值，直接组内标准化会把它变成 -0.7 量级、
   其余全部挤在 0.02 附近，梯度几乎只由一条样本决定。
   所以先用 `shape_reward` 把奖励压到 (-1, 1)，并给否决样本一个固定低分。

2. log π 的量级
   log π 是对 T×D=64 个元素求和，相邻策略的差可以轻松到几十，
   ρ = exp(Δ) 直接爆掉（这就是 2026 年几篇 Flow-GRPO 论文讨论的
   ratio instability）。默认按维度平均 + 裁剪 log-ratio。

3. 组内方差为 0
   如果 M 条候选得分几乎一样（多数场景都合法），优势和梯度都趋近 0。
   `adv_eps` 之外还会返回 `degenerate` 标记，方便训练脚本跳过这种组。
"""

import torch

LOG_RATIO_CLIP = (-5.0, 5.0)


def shape_reward(scores, hard, veto_reward: float = -1.0, scale: float = 3.0):
    """把原始打分压到 (-1, 1)。

    - 硬否决：固定给 veto_reward（默认 -1），不再让 -100 主导方差
    - 通过：tanh(score / scale)，把无界打分变成有界

    Args:
        scores: [..., M]
        hard:   [..., M] bool 或 None
    Returns:
        [..., M] in (veto_reward, 1)
    """
    shaped = torch.tanh(scores / max(scale, 1e-6))
    if hard is not None:
        shaped = torch.where(hard, torch.full_like(shaped, veto_reward), shaped)
    return shaped


def group_advantage(rewards, eps: float = 1e-6, clamp_min=None, zero_degenerate=True):
    """组内标准化优势（GRPO 的核心）。

    Args:
        rewards: [..., G]
        clamp_min: 若给 0，则只保留正优势（PnP 做法）。见下方说明。
        zero_degenerate: 组内几乎无差异时整组优势置 0（而非放大噪声）

    Returns:
        advantages [..., G]，以及该组是否退化（组内几乎无差异）

    为什么可以只保留正优势（clamp_min=0）：
        负优势会把 μ 推向"远离该样本"的方向，但那个方向是任意的——连续动作
        空间里没有"错的另一侧"这种概念，很容易把均值推出数据流形，配合弱 KL
        就会崩。只留正优势等价于 best-of-group 自模仿（与拒绝采样微调同族），
        方差低、方向可控；代价是信号利用率减半、全组皆差时无梯度（靠 IL 项兜底）。
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    adv = (rewards - mean) / (std + eps)
    degenerate = std.squeeze(-1) < 1e-3
    if zero_degenerate:
        adv = torch.where(degenerate.unsqueeze(-1), torch.zeros_like(adv), adv)
    if clamp_min is not None:
        adv = adv.clamp_min(clamp_min)
    return adv, degenerate


def policy_gradient_loss(logp, advantages, valid=None):
    """REINFORCE 形式：-exp(logπ − logπ.detach()) · A。

    这个写法等价于 -A·logπ，但**前向值恒等 1**，反向才产生 ∂logπ/∂θ：

        ∂/∂θ [ -exp(logπ−c)·A ] = -A·exp(0)·∂logπ/∂θ = -A·∂logπ/∂θ

    好处：不需要保存 old logπ，不需要 importance ratio，也就不存在 ratio 爆炸
    （flow 模型的 log π 对均值按 1/σ² 放大，ratio 极易失控）。前提是**每个样本
    只用一遍**（on-policy 单遍）——这也正是我们做不到多 epoch 复用样本时该用的形式。

    valid: 可选 [..., G] 掩码，仅对有效样本求均值，避免零优势样本稀释。
    """
    adv = advantages.detach()
    term = -torch.exp(logp - logp.detach()) * adv
    if valid is not None:
        term = term * valid
        denom = valid.sum().clamp_min(1.0)
        return term.sum() / denom
    return term.mean()


def truncate_advantage(
    rewards, hard, trunc_floor: float = -1.0, zero_degenerate: bool = False, eps: float = 1e-6
):
    """v2 Eq8 → Eq10：先组内 z-score，再截断。

        A = (r − mean)/std            # 组内标准化（不需要 critic）
        A = −1            若硬否决
        A = max(0, A)     其余

    为什么顺序重要（实测）：
        旧顺序是「先把手否决在奖励空间压成 −1，再 z-score，再 clamp_min(0)」。
        −1 是塑形分布的最小值，z-score 之后必然 ≤ 0，再被 clamp_min 抹成 0 ——
        **任何硬否决样本的优势恒为 0**，策略永远学不到「远离碰撞」
        （实测 118 个碰撞样本中 100% 优势为 0）。

    与 group_advantage 的另一个区别：默认 zero_degenerate=False。
        整组都撞时仍保留恒定的 −1 推力（把 μ 推离这一整组），而不是整组清零无梯度。
    """
    adv, degenerate = group_advantage(
        rewards, eps=eps, clamp_min=None, zero_degenerate=zero_degenerate
    )
    if hard is None:
        return adv.clamp_min(0.0), degenerate
    adv = torch.where(
        hard.bool(), torch.full_like(adv, trunc_floor), adv.clamp_min(0.0)
    )
    return adv, degenerate


def grpo_loss(
    logp,
    logp_old,
    advantages,
    logp_ref=None,
    clip: float = 0.2,
    kl_coef: float = 0.0,
    normalize_logp: bool = True,
    numel: int = 1,
    log_ratio_clip=LOG_RATIO_CLIP,
    kl_kind: str = "k3",
):
    """GRPO 裁剪目标 + KL 正则。

    Args:
        logp:      [B, M] 当前策略在**已采样轨迹**上的 log π（带梯度）
        logp_old:  [B, M] 采样时刻的 log π（无梯度）
        advantages:[B, M] 组内标准化优势
        logp_ref:  [B, M] 参考策略（通常是 SFT 模型）的 log π
        normalize_logp: 按元素数平均，抑制 64 维求和带来的比值爆炸
    Returns:
        loss (标量), stats (dict)
    """
    denom = float(numel) if normalize_logp else 1.0
    cur = logp / denom
    old = logp_old / denom

    log_ratio = (cur - old).clamp(*log_ratio_clip)
    ratio = log_ratio.exp()

    surr1 = ratio * advantages
    surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    stats = {
        "policy_loss": policy_loss.detach(),
        "ratio_mean": ratio.detach().mean(),
        "ratio_max": ratio.detach().max(),
        "clip_frac": ((ratio.detach() - 1.0).abs() > clip).float().mean(),
    }

    loss = policy_loss
    if kl_coef > 0.0 and logp_ref is not None:
        ref = logp_ref / denom
        if kl_kind == "k3":
            lr = ref - cur
            kl = (lr.exp() - lr - 1.0).mean()
        else:
            kl = (cur - ref).mean()
        loss = loss + kl_coef * kl
        stats["kl"] = kl.detach()

    stats["logp"] = cur.detach().mean()
    return loss, stats
