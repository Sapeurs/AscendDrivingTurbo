"""场景级 token 融合。

上游 adapter 已经把三路感知压成 token，这里让它们全互连：
agent <-> agent、agent <-> map、agent <-> navi、以及可选的 BEV 特征。
不做 global pooling —— 流匹配头需要保留空间结构。
"""

import torch
import torch.nn as nn

from .attention import SelfAttnBlock


class SceneFusion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.blocks = nn.ModuleList([
            SelfAttnBlock(cfg.d_model, cfg.n_heads, cfg.ffn_ratio, cfg.dropout)
            for _ in range(cfg.fusion_layers)
        ])
        self.ln = nn.LayerNorm(cfg.d_model)

    def forward(self, tokens, mask=None):
        """
        Args:
            tokens: [B, S, D]
            mask:   [B, S] bool，True 有效
        Returns:
            fused: [B, S, D]
        """
        h = tokens
        for blk in self.blocks:
            h = blk(h, key_mask=mask)
        return self.ln(h)


class ModalityDropout(nn.Module):
    """训练时随机整段丢弃一路模态，逼模型学会「激光失效/地图过期」时降级。

    没有这一步，门控/注意力会退化成对单模态的硬依赖。
    """

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, mask, segments, training: bool):
        """
        Args:
            mask: [B, S] bool
            segments: Dict[str, Tuple[int, int]]，各模态在 token 序列中的区间
            training: 只在训练时生效
        """
        if not training or self.p <= 0:
            return mask
        out = mask.clone()
        for name, (start, end) in segments.items():
            if name == "ego":
                # ego token 永不丢弃，否则可能整行全被 mask，注意力退化成均匀分布
                continue
            drop = torch.rand(out.shape[0], device=out.device) < self.p
            if drop.any():
                out[drop, start:end] = False
        return out
