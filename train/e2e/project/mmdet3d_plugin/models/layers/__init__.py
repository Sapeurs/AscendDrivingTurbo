"""基础网络层模块。

该模块实现了各种基础网络层，用于构建更复杂的模型结构。

包含的网络层:
    - MultiScaleDeformableAttention: 多尺度可变形注意力层
    - TransformerEncoderLayer: Transformer 编码器层
"""
import math
from typing import Optional
import torch
import torch.nn.functional as F
from mmengine.model import BaseModule
from torch import nn
from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class MultiScaleDeformableAttention(BaseModule):
    """多尺度可变形注意力层。

    该层实现了多尺度可变形注意力机制，允许查询点在不同尺度的特征图上
    采样关键点和值，提高模型对空间变化的鲁棒性。

    Args:
        embed_dims (int): 嵌入维度
        num_heads (int): 注意力头数
        num_levels (int): 特征尺度数量
        num_points (int): 每个查询点的采样点数
        dropout (float): Dropout 概率
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> attn = MultiScaleDeformableAttention(embed_dims=256, num_heads=8)
        >>> output = attn(query, reference_points, value, value_spatial_shapes)
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_levels: int = 4,
        num_points: int = 4,
        dropout: float = 0.1,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        self.dropout = nn.Dropout(dropout)

        self.sampling_offsets = nn.Linear(embed_dims, num_heads * num_levels * num_points * 2)
        self.attention_weights = nn.Linear(embed_dims, num_heads * num_levels * num_points)
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.sampling_offsets.weight, 0.)
        thetas = torch.arange(self.num_heads, dtype=torch.float32) * (2.0 * math.pi / self.num_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (grid_init / grid_init.abs().max(-1, keepdim=True)[0]).view(
            self.num_heads, 1, 1, 2
        ).repeat(1, self.num_levels, self.num_points, 1)
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))

        nn.init.constant_(self.attention_weights.weight, 0.)
        nn.init.constant_(self.attention_weights.bias, 0.)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.)

    def forward(self, query, reference_points, value, value_spatial_shapes):
        """前向传播。

        Args:
            query: 查询张量 [B, Len_q, C]
            reference_points: 参考点坐标 [B, Len_q, num_levels, 2] 或 [B, Len_q, num_levels, 4]
            value: 值张量 [B, Len_v, C]
            value_spatial_shapes: 值张量的空间形状列表 [(H_0, W_0), (H_1, W_1), ...]

        Returns:
            torch.Tensor: 注意力输出 [B, Len_q, C]
        """
        B, Len_q, _ = query.shape
        _, Len_v, _ = value.shape

        value = self.value_proj(value)
        value = value.view(B, Len_v, self.num_heads, self.embed_dims // self.num_heads)

        sampling_offsets = self.sampling_offsets(query).view(
            B, Len_q, self.num_heads, self.num_levels, self.num_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            B, Len_q, self.num_heads, self.num_levels * self.num_points
        )
        attention_weights = F.softmax(attention_weights, dim=-1).view(
            B, Len_q, self.num_heads, self.num_levels, self.num_points
        )

        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack(
                [torch.tensor(shape[1], dtype=torch.float32, device=query.device),
                 torch.tensor(shape[0], dtype=torch.float32, device=query.device)]
                for shape in value_spatial_shapes
            )
            sampling_locations = (
                reference_points[:, :, None, :, None, :]
                + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
            )
        elif reference_points.shape[-1] == 4:
            sampling_locations = (
                reference_points[:, :, None, :, None, :2]
                + sampling_offsets / self.num_points
                * reference_points[:, :, None, :, None, 2:] * 0.5
            )
        else:
            raise ValueError(f"Invalid reference_points shape: {reference_points.shape}")

        sampling_locations = sampling_locations.clamp(min=0, max=1)
        sampling_locations = sampling_locations * 2 - 1

        head_outputs = []
        for h in range(self.num_heads):
            head_val = value[:, :, h, :]
            head_locs = sampling_locations[:, :, h, :, :, :]
            head_attn_w = attention_weights[:, :, h, :, :]

            level_outputs = []
            for lvl in range(self.num_levels):
                H, W = value_spatial_shapes[lvl]
                lvl_val = head_val.view(B, H, W, -1).permute(0, 3, 1, 2)
                lvl_locs = head_locs[:, :, lvl, :, :].reshape(B, Len_q, self.num_points, 2)

                sampled = F.grid_sample(
                    lvl_val.float(), lvl_locs.float(),
                    mode='bilinear', padding_mode='zeros', align_corners=False
                )

                lvl_attn_w = head_attn_w[:, :, lvl, :].unsqueeze(1)
                weighted = (sampled * lvl_attn_w).sum(dim=-1)
                level_outputs.append(weighted)

            head_out = torch.stack(level_outputs, dim=-1).sum(dim=-1)
            head_outputs.append(head_out)

        output = torch.cat(head_outputs, dim=-1)
        output = self.output_proj(self.dropout(output))
        return output


@MODELS.register_module()
class TransformerEncoderLayer(BaseModule):
    """Transformer 编码器层。

    该层实现了标准的 Transformer 编码器层，包含多头自注意力和前馈网络。

    Args:
        embed_dims (int): 嵌入维度
        num_heads (int): 注意力头数
        feedforward_channels (int): 前馈网络隐藏层维度
        dropout (float): Dropout 概率
        init_cfg (Optional[dict]): 初始化配置

    Examples:
        >>> layer = TransformerEncoderLayer(embed_dims=256, num_heads=8)
        >>> output = layer(x)
    """

    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        feedforward_channels: int = 1024,
        dropout: float = 0.1,
        init_cfg: Optional[dict] = None,
    ):
        super().__init__(init_cfg=init_cfg)
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.feedforward_channels = feedforward_channels
        self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, feedforward_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_channels, embed_dims),
        )
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, x):
        """前向传播。

        Args:
            x (torch.Tensor): 输入张量

        Returns:
            torch.Tensor: 编码器层输出
        """
        x = self.norm1(x + self.attn(x, x, x)[0])
        x = self.norm2(x + self.ffn(x))
        return x
