"""GRPO rollout：η=1 随机 DDIM 采样 M×R 条轨迹并打分（无梯度）。

原本长在 `train_grpo.py`（手写循环训练）里，那份循环已删除；但 MMEngine 的
GRPO 训练步（`models/mmengine_api.py` 的 `PlanningNetGRPO.train_step`）仍然
需要这段采样逻辑，所以抽成独立模块，两边共用同一份实现。

采样口径（v2 §4.4）：组 = 锚点内的 R 条。同一个锚点采 R 条轨迹，组内比较
优势，跨锚点不比较 —— 锚点之间本身难度不同，混在一起比会把「简单锚点
得高分」误当成好策略。
"""

import torch

from models.grpo import shape_reward
from models.planning_model import traj2d_to_4d


@torch.no_grad()
def rollout(model, scorer, batch, r_per_anchor, eta, cfg):
    """η=1 随机 DDIM 采样 M×R 条轨迹并打分（无梯度）。

    Args:
        r_per_anchor: 每个锚点采 R 条，组 = 锚点内的 R 条（v2 §4.4）
        cfg: 全局配置（grpo.veto_reward / reward_scale）
    Returns:
        dict: traj_m4d [B, M*R, T, 4] 米制，shaped [B, M*R]，
              hard [B, M*R] or None，chain 采样链（供 log π 重算）
    """
    traj_n, _, _, chain = model.generate_modes(
        batch, eta=eta, r_per_anchor=r_per_anchor, return_chain=True
    )
    traj_m = model._denorm(traj_n)                       # [B, M*R, T, 2] 米制
    traj_m4d = traj2d_to_4d(traj_m)                      # [B, M*R, T, 4] 供规则打分
    out = scorer.score(traj_m4d, batch)
    shaped = shape_reward(
        out["score"], out.get("hard"), cfg.grpo.veto_reward, cfg.grpo.reward_scale
    )
    return {
        "traj_m4d": traj_m4d,
        "score": out["score"],
        "shaped": shaped,
        "hard": out.get("hard"),
        "chain": chain,
    }
