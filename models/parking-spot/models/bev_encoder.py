"""
BEV Encoder — 将多视角图像特征投影到鸟瞰图（Bird's-Eye-View）表示。

使用可学习的 BEV 查询网格，通过交叉注意力从多视角图像特征中聚合信息，
生成 BEV 特征图供后续检测 Decoder 使用。

类似 BEVFormer 的 BEV Encoder 设计。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional


class BEVEncoder(nn.Module):
    """BEV Encoder with learnable BEV queries and cross-attention.

    Args:
        bev_h: BEV 特征图高度。
        bev_w: BEV 特征图宽度。
        embed_dims: 特征维度。
        num_heads: 注意力头数。
        num_layers: BEV Encoder 层数。
        num_cams: 相机数量。
    """

    def __init__(self, bev_h=100, bev_w=100, embed_dims=256,
                 num_heads=8, num_layers=2, num_cams=4):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.embed_dims = embed_dims
        self.num_layers = num_layers
        self.num_cams = num_cams

        # 可学习的 BEV 查询嵌入
        self.bev_embedding = nn.Embedding(bev_h * bev_w, embed_dims)
        self.level_embedding = nn.Embedding(1, embed_dims)  # 单尺度

        # BEV Encoder 层
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(BEVEncoderLayer(embed_dims, num_heads))

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.uniform_(self.bev_embedding.weight, -0.1, 0.1)
        nn.init.zeros_(self.level_embedding.weight)

    def forward(self, mlvl_feats, bev_queries, reference_points):
        """
        Args:
            mlvl_feats: List of [B*num_cams, C, H_f, W_f] 多尺度特征。
            bev_queries: [B, bev_h*bev_w, embed_dims] BEV 查询。
            reference_points: [B, bev_h*bev_w, 2] 归一化参考点 (0~1)。

        Returns:
            bev_feat: [B, embed_dims, bev_h, bev_w] BEV 特征。
        """
        B = bev_queries.shape[0]
        output = bev_queries

        for layer in self.layers:
            output = layer(output, mlvl_feats, reference_points)

        # Reshape to BEV feature map
        bev_feat = output.permute(0, 2, 1).reshape(
            B, self.embed_dims, self.bev_h, self.bev_w
        )
        return bev_feat


class BEVEncoderLayer(nn.Module):
    """单层 BEV Encoder: Self-Attention + Cross-Attention + FFN。"""

    def __init__(self, embed_dims=256, num_heads=8, ffn_ratio=2):
        super().__init__()

        # Self-attention among BEV queries
        self.self_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=0.1, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dims)

        # Cross-attention to image features
        self.cross_attn = BEVCrossAttention(embed_dims, num_heads)
        self.norm2 = nn.LayerNorm(embed_dims)

        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * ffn_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims * ffn_ratio, embed_dims),
        )
        self.norm3 = nn.LayerNorm(embed_dims)

    def forward(self, query, mlvl_feats, reference_points):
        """
        Args:
            query: [B, N, C] BEV queries。
            mlvl_feats: List of image features。
            reference_points: [B, N, 2] 参考点。
        """
        B, N, C = query.shape

        # 1. Self-attention
        query = self.norm1(query + self.self_attn(query, query, query)[0])

        # 2. Cross-attention to image features
        # Flatten multi-level features
        feat_flatten = self._flatten_feats(mlvl_feats)  # [B, L, C]
        query = self.norm2(query + self.cross_attn(
            query, feat_flatten, reference_points
        ))

        # 3. FFN
        query = self.norm3(query + self.ffn(query))

        return query

    def _flatten_feats(self, mlvl_feats):
        """Flatten multi-level features to [B, total_tokens, C]。"""
        B = mlvl_feats[0].shape[0]
        flat_feats = []
        for feat in mlvl_feats:
            BnC, C, H, W = feat.shape
            # Assume B = B_batch * num_cams, need to reshape
            feat_flat = feat.flatten(2).permute(0, 2, 1)  # [BnC, HW, C]
            flat_feats.append(feat_flat)
        # Concatenate all levels
        return torch.cat(flat_feats, dim=1)


class BEVCrossAttention(nn.Module):
    """简化的交叉注意力（用于 BEV 查询聚合图像特征）。"""

    def __init__(self, embed_dims=256, num_heads=8):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.k_proj = nn.Linear(embed_dims, embed_dims)
        self.v_proj = nn.Linear(embed_dims, embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)

    def forward(self, query, key_value, reference_points):
        """
        Args:
            query: [B, N_q, C]
            key_value: [B, N_kv, C]
            reference_points: [B, N_q, 2] (未使用，简化实现)
        """
        B, N_q, C = query.shape
        N_kv = key_value.shape[1]

        q = self.q_proj(query).reshape(B, N_q, self.num_heads, C // self.num_heads)
        k = self.k_proj(key_value).reshape(B, N_kv, self.num_heads, C // self.num_heads)
        v = self.v_proj(key_value).reshape(B, N_kv, self.num_heads, C // self.num_heads)

        # Transpose for attention: [B, heads, N, dim]
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(C // self.num_heads)
        attn = attn.softmax(dim=-1)

        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N_q, C)
        return self.out_proj(out)
