"""
Refinement Module — 迭代式锚点/Box 精化模块。

每层 Decoder 根据当前查询特征预测:
  - cls_logits: 分类 logits [B, N, 3] (平行/垂直/倾斜)
  - occ_logits: 占用 logits [B, N, 2] (占用/空闲)
  - fuzzy_logits: 模糊 logits [B, N, 2] (清晰/模糊)
  - coords: sigmoid 归一化坐标 [B, N, 8] (4角点×2)
"""

import torch
import torch.nn as nn
from typing import Dict


class RefinementModule(nn.Module):
    """迭代式锚点精化模块。

    Args:
        embed_dims: 查询特征维度。
        anchor_dim: 锚点维度（6: cx, cy, cz, w, h, yaw）。
        num_cls: 分类类别数 (3: 平行/垂直/倾斜)。
        num_occupancy: 占用状态类别数 (2: 占用/空闲)。
        num_fuzzy: 模糊状态类别数 (2: 清晰/模糊)。
        coord_dim: 坐标输出维度 (8: 4角点×2)。
        num_reg_fcs: 回归分支 FC 层数。
    """

    def __init__(self, embed_dims=256, anchor_dim=6,
                 num_cls=3, num_occupancy=2, num_fuzzy=2,
                 coord_dim=8, num_reg_fcs=2):
        super().__init__()
        self.embed_dims = embed_dims
        self.anchor_dim = anchor_dim
        self.num_cls = num_cls
        self.num_occupancy = num_occupancy
        self.num_fuzzy = num_fuzzy
        self.coord_dim = coord_dim

        # 锚点回归分支 (内部迭代更新用)
        reg_layers = []
        for i in range(num_reg_fcs):
            reg_layers.append(nn.Linear(embed_dims, embed_dims))
            reg_layers.append(nn.ReLU(inplace=True))
        reg_layers.append(nn.Linear(embed_dims, anchor_dim))
        self.anchor_reg = nn.Sequential(*reg_layers)

        # 坐标回归分支: 输出 sigmoid 归一化坐标 [B, N, 8]
        coord_layers = []
        for i in range(num_reg_fcs):
            coord_layers.append(nn.Linear(embed_dims, embed_dims))
            coord_layers.append(nn.ReLU(inplace=True))
        coord_layers.append(nn.Linear(embed_dims, coord_dim))
        self.coord_reg = nn.Sequential(*coord_layers)

        # 分类分支: 平行/垂直/倾斜 (3类)
        self.cls_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, num_cls),
        )

        # 占用状态分支: 占用/空闲 (2类)
        self.occ_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, num_occupancy),
        )

        # 模糊状态分支: 清晰/模糊 (2类)
        self.fuzzy_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dims, num_fuzzy),
        )

        self._reset_parameters()

    def _reset_parameters(self):
        # 初始化回归分支输出为 0
        nn.init.zeros_(self.anchor_reg[-1].weight)
        nn.init.zeros_(self.anchor_reg[-1].bias)
        nn.init.zeros_(self.coord_reg[-1].weight)
        nn.init.zeros_(self.coord_reg[-1].bias)

    def forward(self, query, anchor):
        """精化锚点参数并输出预测。

        Args:
            query: [B, N, C] 查询特征。
            anchor: [B, N, anchor_dim] 当前锚点参数。

        Returns:
            Dict with:
                new_anchor: [B, N, anchor_dim] 精化后的锚点 (内部使用)
                cls_logits: [B, N, 3] 分类 logits
                occ_logits: [B, N, 2] 占用 logits
                fuzzy_logits: [B, N, 2] 模糊 logits
                coords: [B, N, 8] sigmoid 归一化坐标 (4角点×2)
        """
        # 锚点更新 (内部迭代)
        delta = self.anchor_reg(query)
        new_anchor = self._refine_anchor(anchor, delta)

        # 各分支预测
        cls_logits = self.cls_branch(query)          # [B, N, 3]
        occ_logits = self.occ_branch(query)          # [B, N, 2]
        fuzzy_logits = self.fuzzy_branch(query)      # [B, N, 2]

        # 坐标回归 + sigmoid 归一化到 [0, 1]
        raw_coords = self.coord_reg(query)           # [B, N, 8]
        coords = torch.sigmoid(raw_coords)           # [B, N, 8]

        return {
            'new_anchor': new_anchor,
            'cls_logits': cls_logits,
            'occ_logits': occ_logits,
            'fuzzy_logits': fuzzy_logits,
            'coords': coords,
        }

    def _refine_anchor(self, anchor, delta):
        """应用更新量到锚点。

        Args:
            anchor: [B, N, 6] (cx, cy, cz, w, h, yaw)
            delta: [B, N, 6] 更新量

        Returns:
            new_anchor: [B, N, 6]
        """
        new_cx = anchor[..., 0] + delta[..., 0]
        new_cy = anchor[..., 1] + delta[..., 1]
        new_cz = anchor[..., 2] + delta[..., 2]
        new_w = anchor[..., 3] * torch.exp(delta[..., 3].clamp(-5, 5))
        new_h = anchor[..., 4] * torch.exp(delta[..., 4].clamp(-5, 5))
        new_yaw = anchor[..., 5] + delta[..., 5]

        return torch.stack([new_cx, new_cy, new_cz, new_w, new_h, new_yaw], dim=-1)
