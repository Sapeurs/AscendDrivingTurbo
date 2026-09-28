"""
Instance Bank — 可学习的查询/锚点库。

提供 64 个可学习的查询嵌入和对应的 3D 参考锚点，
作为检测 Decoder 的初始候选。

类似 Sparse4D 的 Instance Bank 设计。
"""

import torch
import torch.nn as nn
from typing import Tuple


class InstanceBank(nn.Module):
    """可学习的实例查询和锚点库。

    Args:
        num_query: 查询数量（64）。
        embed_dims: 查询特征维度。
        anchor_dim: 锚点维度（6: cx, cy, cz, w, h, yaw）。
    """

    def __init__(self, num_query=64, embed_dims=256, anchor_dim=6):
        super().__init__()
        self.num_query = num_query
        self.embed_dims = embed_dims
        self.anchor_dim = anchor_dim

        # 可学习的查询嵌入
        self.query_embedding = nn.Embedding(num_query, embed_dims)

        # 可学习的锚点参数（参考点 + 尺寸）
        # 初始化为均匀分布在检测范围内的锚点
        self.anchor_embedding = nn.Embedding(num_query, anchor_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.uniform_(self.query_embedding.weight, -0.1, 0.1)

        # 初始化锚点为均匀分布的参考点
        # [cx, cy, cz, w, h, yaw] 归一化到 [0, 1]
        anchor_init = torch.rand(self.num_query, self.anchor_dim)
        # 尺寸 (w, h) 初始化为较小的值
        anchor_init[:, 3:] = 0.1
        self.anchor_embedding.weight.data.copy_(anchor_init)

    def forward(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """生成初始查询和锚点。

        Args:
            batch_size: 批次大小。

        Returns:
            query: [B, num_query, embed_dims] 查询特征。
            anchor: [B, num_query, anchor_dim] 锚点参数。
        """
        query = self.query_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
        anchor = self.anchor_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)

        # 添加微小噪声以打破对称性
        if self.training:
            query = query + torch.randn_like(query) * 0.01
            anchor = anchor + torch.randn_like(anchor) * 0.01

        return query, anchor

    def get_anchors(self, batch_size: int) -> torch.Tensor:
        """仅获取锚点参数。"""
        return self.anchor_embedding.weight.unsqueeze(0).expand(batch_size, -1, -1)
