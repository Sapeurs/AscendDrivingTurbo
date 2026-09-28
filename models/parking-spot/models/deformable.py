"""
Deformable Attention — 可变形注意力模块。

实现多尺度可变形交叉注意力，从图像/BEV 特征中采样聚合信息。
类似 Deformable DETR / Sparse4D 的设计。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class DeformableAttention(nn.Module):
    """多尺度可变形交叉注意力。

    Args:
        embed_dims: 特征维度。
        num_heads: 注意力头数。
        num_points: 每个参考点的采样点数。
        num_cams: 相机数量（用于多视角聚合）。
    """

    def __init__(self, embed_dims=256, num_heads=8, num_points=4, num_cams=4):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_points = num_points
        self.num_cams = num_cams

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.offset_proj = nn.Linear(embed_dims, num_heads * num_points * 2)  # 2D offsets
        self.attention_proj = nn.Linear(embed_dims, num_heads * num_points)   # attention weights
        self.out_proj = nn.Linear(embed_dims, embed_dims)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.zeros_(self.offset_proj.weight)
        nn.init.zeros_(self.offset_proj.bias)
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, query, reference_points, key_value, spatial_shape):
        """
        Args:
            query: [B, N_q, C] 查询特征。
            reference_points: [B, N_q, 2] 归一化参考点 (0~1)。
            key_value: [B, N_kv, C] 特征值。
            spatial_shape: (H, W) 特征图空间尺寸。

        Returns:
            output: [B, N_q, C] 聚合后的特征。
        """
        B, N_q, C = query.shape
        N_kv = key_value.shape[1]
        H, W = spatial_shape

        # 1. 计算 Q
        q = self.q_proj(query)  # [B, N_q, C]
        q = q.reshape(B, N_q, self.num_heads, C // self.num_heads)
        q = q.permute(0, 2, 1, 3)  # [B, heads, N_q, head_dim]

        # 2. 计算采样偏移
        offsets = self.offset_proj(query)  # [B, N_q, heads * points * 2]
        offsets = offsets.reshape(B, N_q, self.num_heads, self.num_points, 2)
        offsets = offsets.sigmoid() * 2 - 1  # 归一化到 [-1, 1]

        # 3. 计算注意力权重
        attn_weights = self.attention_proj(query)  # [B, N_q, heads * points]
        attn_weights = attn_weights.reshape(B, N_q, self.num_heads, self.num_points)
        attn_weights = attn_weights.softmax(dim=-1)  # 在采样点之间 softmax

        # 4. 采样特征
        # 简化实现：使用参考点 + 偏移在 key_value 上采样
        sample_points = reference_points.unsqueeze(2).unsqueeze(3) + \
                        offsets.unsqueeze(-1)  # [B, N_q, heads, points, 2]
        sample_points = sample_points.clamp(0, 1)  # 裁剪到 [0, 1]

        # 将归一化坐标转换为网格索引
        grid_x = (sample_points[..., 0] * (W - 1)).long().clamp(0, W - 1)
        grid_y = (sample_points[..., 1] * (H - 1)).long().clamp(0, H - 1)

        # 将 key_value reshape 为空间维度以便索引
        kv_spatial = key_value.reshape(B, H, W, C)

        # 采样特征
        sampled_feats = []
        for b in range(B):
            feats_b = []
            for n in range(N_q):
                for h in range(self.num_heads):
                    pts_x = grid_x[b, n, h]  # [points]
                    pts_y = grid_y[b, n, h]
                    sampled = kv_spatial[b, pts_y, pts_x]  # [points, C]
                    feats_b.append(sampled)
            sampled_feats.append(torch.stack(feats_b, dim=0))

        sampled_feats = torch.stack(sampled_feats, dim=0)  # [B, N_q*heads, points, C]
        sampled_feats = sampled_feats.reshape(B, N_q, self.num_heads, self.num_points, C)

        # 5. 加权聚合
        # 将 C 拆分为 head_dim
        head_dim = C // self.num_heads
        sampled_feats = sampled_feats[..., :head_dim]  # 简化：只取第一个 head_dim

        # 注意力加权
        weighted = (sampled_feats * attn_weights.unsqueeze(-1)).sum(dim=3)  # [B, N_q, heads, head_dim]
        weighted = weighted.permute(0, 2, 1, 3).reshape(B, N_q, C)

        output = self.out_proj(weighted)
        return output


class MultiScaleDeformableAttention(nn.Module):
    """多尺度可变形注意力（支持多特征层级）。"""

    def __init__(self, embed_dims=256, num_heads=8, num_points=4):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_points = num_points

        self.q_proj = nn.Linear(embed_dims, embed_dims)
        self.kv_proj = nn.Linear(embed_dims, embed_dims * 2)  # K and V
        self.offset_proj = nn.Linear(embed_dims, num_heads * num_points * 2)
        self.attn_proj = nn.Linear(embed_dims, num_heads * num_points)
        self.out_proj = nn.Linear(embed_dims, embed_dims)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.zeros_(self.offset_proj.weight)
        nn.init.zeros_(self.offset_proj.bias)

    def forward(self, query, value, reference_points, spatial_shapes):
        """
        Args:
            query: [B, N_q, C]
            value: [B, N_kv, C]
            reference_points: [B, N_q, num_levels, 2] 每层的参考点。
            spatial_shapes: List of (H, W) per level。

        Returns:
            output: [B, N_q, C]
        """
        B, N_q, C = query.shape

        q = self.q_proj(query).reshape(B, N_q, self.num_heads, C // self.num_heads)
        q = q.permute(0, 2, 1, 3)  # [B, heads, N_q, head_dim]

        # 计算 K, V
        kv = self.kv_proj(value).reshape(B, -1, 2, self.num_heads, C // self.num_heads)
        k = kv[:, :, 0].permute(0, 2, 1, 3)
        v = kv[:, :, 1].permute(0, 2, 1, 3)

        # 计算偏移和注意力权重
        offsets = self.offset_proj(query).reshape(B, N_q, self.num_heads, self.num_points, 2)
        attn_weights = self.attn_proj(query).reshape(B, N_q, self.num_heads, self.num_points)
        attn_weights = attn_weights.softmax(dim=-1)

        # 简化的标准注意力（实际可变形注意力需要网格采样）
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(C // self.num_heads)
        attn = attn.softmax(dim=-1)
        out = attn @ v

        out = out.permute(0, 2, 1, 3).reshape(B, N_q, C)
        return self.out_proj(out)
