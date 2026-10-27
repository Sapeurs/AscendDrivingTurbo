"""截断扩散去噪器（简化版，对齐 v1 §3/§4.1；设计说明见 README.md §6.3）。

预测「相对锚点的 offset」Δ（v1 Eq1 的 predict-offset 形式），干净轨迹
τ̂ = a_k + Δ。2D 轨迹（x, y）输入，航向由差分反算（见 README.md §6.4）。

简化结构（与论文级联解码器的差异）：
    2 块 ×（waypoint 自注意力 + 场景交叉注意力 + FFN）
    时间步经 Fourier + MLP 在输入处广播一次（省略每层 FiLM 注入）
    无 Stage-C 级联去噪器（选择器独立，见 models/selector.py）

参数估算（d=256, h=8, 2 块）：traj_in 1.0K + waypoint_pos 4.1K + t_mlp 98.8K
+ 每块 (SelfAttnBlock 789.8K + CrossAttnBlock 789.8K) × 2 + out 0.5K ≈ 3.47M。
"""

import math

import torch
import torch.nn as nn

from .attention import CrossAttnBlock, SelfAttnBlock


def timestep_embedding(t, dim: int, max_period: float = 10000.0):
    """Fourier 时间嵌入：sin/cos 对，输入 int 步 1..T_trunc。"""
    t = t.reshape(-1).to(torch.float32)
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TruncDiffusionHead(nn.Module):
    """截断扩散去噪器：输入 (x_t, 锚点, 场景 token, 时间步) → offset Δ。

    Args:
        x_t: [B, T, 2] 加噪轨迹（归一化）
        t: [B] int，当前扩散步（1..T_trunc）
        anchor: [B, T, 2] 该样本的锚点（归一化）
        scene: [B, S, D] 融合后的场景 token
        scene_mask: [B, S] bool
    Returns:
        offset: [B, T, 2]（Δ = τ̂ − a_k，v1 Eq1 的 predict-offset）
    """

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.traj_in = nn.Linear(4, d)                 # cat(x_t, anchor)，各 2 维
        self.waypoint_pos = nn.Parameter(torch.zeros(1, cfg.traj_len, d))
        t_dim = getattr(cfg, "t_emb_dim", 64)
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.blocks = nn.ModuleList()
        for _ in range(getattr(cfg, "head_layers", 2)):
            self.blocks.append(SelfAttnBlock(d, cfg.n_heads, cfg.ffn_ratio, cfg.dropout))
            self.blocks.append(CrossAttnBlock(d, cfg.n_heads, cfg.ffn_ratio, cfg.dropout))
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)
        # 零初始化：初始输出 Δ=0，τ̂=a_k（首步轨迹即锚点，物理可行起步）
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x_t, t, anchor, scene, scene_mask=None):
        b = x_t.shape[0]
        t_dim = self.t_mlp[0].in_features
        h = self.traj_in(torch.cat([x_t, anchor], dim=-1)) + self.waypoint_pos
        h = h + self.t_mlp(timestep_embedding(t, t_dim)).unsqueeze(1)
        for blk in self.blocks:
            if isinstance(blk, SelfAttnBlock):
                h = blk(h)
            else:
                h = blk(h, scene, memory_mask=scene_mask)
        return self.out(self.ln(h))
