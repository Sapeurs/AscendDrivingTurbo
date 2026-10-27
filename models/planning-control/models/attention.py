"""Reusable attention blocks.

手写 matmul + softmax 实现，不使用 F.scaled_dot_product_attention：
昇腾上 SDPA 的融合算子支持与 torch 版本强相关，手写版本行为最稳定，
也便于后续用 AscendC 自定义算子替换。
"""

import torch
import torch.nn as nn

# masked_fill 用的极小值。不用 -inf 是为了避免整行被 mask 时 softmax 产生 NaN。
NEG_INF = -1e4


class MultiheadAttention(nn.Module):
    """标准多头注意力，自注意力与交叉注意力共用。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须被 n_heads 整除"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value=None, key_mask=None):
        """
        Args:
            query: [B, Nq, D]
            key_value: [B, Nk, D]，为 None 时做自注意力
            key_mask: [B, Nk] bool，True 表示有效位置
        Returns:
            [B, Nq, D]
        """
        if key_value is None:
            key_value = query

        b, nq, _ = query.shape
        nk = key_value.shape[1]

        q = self.q_proj(query).reshape(b, nq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).reshape(b, nk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).reshape(b, nk, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [B, h, Nq, Nk]
        if key_mask is not None:
            padding = (~key_mask).to(attn.dtype).unsqueeze(1).unsqueeze(2)
            attn = attn + padding * NEG_INF
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)                                   # [B, h, Nq, dh]
        out = out.transpose(1, 2).reshape(b, nq, self.n_heads * self.head_dim)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class SelfAttnBlock(nn.Module):
    """Pre-LN 自注意力块。"""

    def __init__(self, d_model, n_heads, ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiheadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, ratio, dropout)

    def forward(self, x, key_mask=None):
        x = x + self.attn(self.ln1(x), key_mask=key_mask)
        x = x + self.ffn(self.ln2(x))
        return x


class CrossAttnBlock(nn.Module):
    """Pre-LN 交叉注意力块：query 侧无 mask，key/value 侧可 mask。"""

    def __init__(self, d_model, n_heads, ratio=4, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiheadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, ratio, dropout)

    def forward(self, x, memory, memory_mask=None):
        x = x + self.attn(self.ln1(x), memory, key_mask=memory_mask)
        x = x + self.ffn(self.ln2(x))
        return x
