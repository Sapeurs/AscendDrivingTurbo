"""
Detection Decoder — 基于查询的检测解码器。

实现 4 层 Decoder，每层包含：
1. Self-Attention（查询之间的交互）
2. Cross-Attention（查询与 BEV 特征的交互）
3. FFN（特征更新）
4. Refinement（迭代预测）

输出格式 (堆叠后):
  - cls_logits: [4, B, 64, 3] 分类 logits (平行/垂直/倾斜)
  - occ_logits: [4, B, 64, 2] 占用 logits (占用/空闲)
  - fuzzy_logits: [4, B, 64, 2] 模糊 logits (清晰/模糊)
  - coords: [4, B, 64, 8] sigmoid 归一化坐标 (4角点×2)
"""

import torch
import torch.nn as nn
from typing import Dict

from .deformable import DeformableAttention
from .refine import RefinementModule


class DetectionDecoder(nn.Module):
    """多层查询检测 Decoder。

    Args:
        embed_dims: 特征维度。
        num_layers: Decoder 层数（4）。
        num_heads: 注意力头数。
        num_points: 可变形注意力采样点数。
        anchor_dim: 锚点维度。
        num_cls: 分类类别数 (3)。
        num_occupancy: 占用状态类别数 (2)。
        num_fuzzy: 模糊状态类别数 (2)。
        coord_dim: 坐标输出维度 (8)。
        num_reg_fcs: 回归分支 FC 层数。
    """

    def __init__(self, embed_dims=256, num_layers=4, num_heads=8,
                 num_points=4, anchor_dim=6,
                 num_cls=3, num_occupancy=2, num_fuzzy=2,
                 coord_dim=8, num_reg_fcs=2):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_layers = num_layers

        # Decoder 层
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(DecoderLayer(
                embed_dims=embed_dims,
                num_heads=num_heads,
                num_points=num_points,
                anchor_dim=anchor_dim,
                num_cls=num_cls,
                num_occupancy=num_occupancy,
                num_fuzzy=num_fuzzy,
                coord_dim=coord_dim,
                num_reg_fcs=num_reg_fcs,
            ))

    def forward(self, query, anchor, bev_feat, bev_shape):
        """
        Args:
            query: [B, N_query, C] 初始查询特征。
            anchor: [B, N_query, anchor_dim] 初始锚点。
            bev_feat: [B, C, H_bev, W_bev] BEV 特征。
            bev_shape: (H_bev, W_bev)。

        Returns:
            Dict with stacked outputs (每层堆叠):
                cls_logits: [4, B, 64, 3]
                occ_logits: [4, B, 64, 2]
                fuzzy_logits: [4, B, 64, 2]
                coords: [4, B, 64, 8]
            final_query: [B, N_query, C] 最终查询特征。
        """
        B, C, H, W = bev_feat.shape

        # Flatten BEV feature
        bev_flat = bev_feat.flatten(2).permute(0, 2, 1)

        # 计算参考点
        reference_points = self._anchor_to_reference(anchor, bev_shape)

        # 收集每层输出
        all_cls = []
        all_occ = []
        all_fuzzy = []
        all_coords = []

        output_query = query
        output_anchor = anchor

        for layer in self.layers:
            output_query, output_anchor, preds = layer(
                output_query, output_anchor, bev_flat, reference_points, bev_shape
            )

            all_cls.append(preds['cls_logits'])
            all_occ.append(preds['occ_logits'])
            all_fuzzy.append(preds['fuzzy_logits'])
            all_coords.append(preds['coords'])

            # 更新参考点
            reference_points = self._anchor_to_reference(output_anchor, bev_shape)

        # 堆叠: [num_layers, B, N_query, dim]
        outputs = {
            'cls_logits': torch.stack(all_cls, dim=0),        # [4, B, 64, 3]
            'occ_logits': torch.stack(all_occ, dim=0),        # [4, B, 64, 2]
            'fuzzy_logits': torch.stack(all_fuzzy, dim=0),    # [4, B, 64, 2]
            'coords': torch.stack(all_coords, dim=0),         # [4, B, 64, 8]
        }

        return outputs, output_query

    def _anchor_to_reference(self, anchor, bev_shape):
        """将锚点坐标转换为归一化参考点。"""
        x_range = (-30.0, 30.0)
        y_range = (-15.0, 15.0)

        cx = anchor[..., 0]
        cy = anchor[..., 1]

        ref_x = (cx - x_range[0]) / (x_range[1] - x_range[0])
        ref_y = (cy - y_range[0]) / (y_range[1] - y_range[0])

        ref_points = torch.stack([ref_x, ref_y], dim=-1)
        return ref_points.clamp(0, 1)


class DecoderLayer(nn.Module):
    """单层 Decoder: Self-Attn + Cross-Attn + FFN + Refinement。"""

    def __init__(self, embed_dims=256, num_heads=8, num_points=4,
                 anchor_dim=6, num_cls=3, num_occupancy=2, num_fuzzy=2,
                 coord_dim=8, num_reg_fcs=2):
        super().__init__()

        # 1. Self-Attention
        self.self_attn = nn.MultiheadAttention(
            embed_dims, num_heads, dropout=0.1, batch_first=True
        )
        self.norm1 = nn.LayerNorm(embed_dims)

        # 2. Cross-Attention
        self.cross_attn = DeformableAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            num_points=num_points,
        )
        self.norm2 = nn.LayerNorm(embed_dims)

        # 3. FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims * 2, embed_dims),
        )
        self.norm3 = nn.LayerNorm(embed_dims)

        # 4. Refinement
        self.refine = RefinementModule(
            embed_dims=embed_dims,
            anchor_dim=anchor_dim,
            num_cls=num_cls,
            num_occupancy=num_occupancy,
            num_fuzzy=num_fuzzy,
            coord_dim=coord_dim,
            num_reg_fcs=num_reg_fcs,
        )

    def forward(self, query, anchor, bev_feat, reference_points, bev_shape):
        """
        Args:
            query: [B, N, C]
            anchor: [B, N, anchor_dim]
            bev_feat: [B, N_bev, C]
            reference_points: [B, N, 2]
            bev_shape: (H, W)

        Returns:
            query: [B, N, C]
            anchor: [B, N, anchor_dim]
            preds: Dict with cls_logits, occ_logits, fuzzy_logits, coords
        """
        # 1. Self-Attention
        query = self.norm1(query + self.self_attn(query, query, query)[0])

        # 2. Cross-Attention
        query = self.norm2(query + self.cross_attn(
            query, reference_points, bev_feat, bev_shape
        ))

        # 3. FFN
        query = self.norm3(query + self.ffn(query))

        # 4. Refinement
        preds = self.refine(query, anchor)
        anchor = preds['new_anchor']

        return query, anchor, preds
