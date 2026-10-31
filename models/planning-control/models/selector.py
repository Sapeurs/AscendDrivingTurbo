"""简化两阶段选择器（v2 §4.6 的极简版）。

coarse：意图分数 s_k（去噪器旁的轻量头，Linear(256→M)，BCE 监督）→ top-k
fine：对 top-k 候选，轨迹坐标投影 + waypoint pos → 1 个交叉注意力块 attend
      场景 token → 时间维 mean → MLP → 分数
损失：BCE（正样本 = 规则 reward 最优）+ Margin-Rank（v2 Eq11，学相对序，
      只要求正样本分数比负样本高 margin，不回归绝对值）。

推理决策链（inference.py / planning_model.inference）：
    veto_then_learned（默认）：规则硬否决剔除 → fine 排序（确定性安全兜底）
    learned：fine 分数直接排序
    reward / prior：见 planning_model.inference

参数估算：traj_proj 0.5K + waypoint_pos 4.1K + CrossAttnBlock 789.8K + head 0.3K ≈ 0.79M。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import CrossAttnBlock


class SimpleSelector(nn.Module):
    """fine scorer：候选轨迹 → 场景 token → 分数。"""

    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        d = m.d_model
        self.traj_proj = nn.Linear(2, d)               # 候选轨迹坐标投影（归一化）
        self.waypoint_pos = nn.Parameter(torch.zeros(1, m.traj_len, d))
        self.blocks = nn.ModuleList([
            CrossAttnBlock(d, m.n_heads, m.ffn_ratio, m.dropout)
            for _ in range(getattr(m, "selector_layers", 1))
        ])
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, traj_norm, scene, scene_mask=None):
        """对 M 条候选打分。

        Args:
            traj_norm: [B, M, T, 2] 归一化候选轨迹（2D）
            scene: [B, S, D]
            scene_mask: [B, S] bool
        Returns:
            scores: [B, M] logits
        """
        b, m, t, _ = traj_norm.shape
        q = self.traj_proj(traj_norm.reshape(b * m, t, 2)) + self.waypoint_pos  # [B*M, T, D]
        s = scene.unsqueeze(1).expand(b, m, -1, -1).reshape(b * m, *scene.shape[1:])
        mask = None
        if scene_mask is not None:
            mask = scene_mask.unsqueeze(1).expand(b, m, -1).reshape(b * m, scene_mask.shape[1])
        for blk in self.blocks:
            q = blk(q, s, memory_mask=mask)
        h = q.mean(dim=1)                                                      # [B*M, D]
        return self.head(h).reshape(b, m)


def selector_loss(scores, labels, margin: float = 0.1):
    """BCE + Margin-Rank（v2 Eq11）。

    Args:
        scores: [B, M] fine logits
        labels: [B, M] float，1 = 正样本（规则 reward 最优）
    Returns:
        (bce, rank) 两个标量
    """
    bce = F.binary_cross_entropy_with_logits(scores, labels.float())
    pos = scores[labels > 0]
    neg = scores[labels == 0]
    if pos.numel() > 0 and neg.numel() > 0:
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)     # [P, N]
        rank = F.relu(margin - diff).mean()
    else:
        rank = scores.new_zeros(())
    return bce, rank
