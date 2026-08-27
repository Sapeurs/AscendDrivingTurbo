"""
SparseTLHead — Board-level attribute recognition sub-head.

Takes decoder output queries and runs 3 additional decoder layers
followed by 7 task-specific heads for fine-grained traffic light attributes.
"""

import torch
import torch.nn as nn


class SparseTLDecoderLayer(nn.Module):
    """Single decoder layer for SparseTLHead: Self-Attn → FFN."""

    def __init__(self, embed_dims=128, num_heads=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dims)
        self.attn = nn.MultiheadAttention(
            embed_dims, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, embed_dims * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(embed_dims * 4, embed_dims),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        # Self-attention
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + attn_out
        # FFN
        x = x + self.ffn(self.norm2(x))
        return x


class SparseTLHead(nn.Module):
    """Board-level traffic light attribute recognition head.

    Processes decoder output queries through 3 TL decoder layers,
    then predicts 7 attribute tasks.

    Tasks:
        color:            4 classes (board-level color)
        blink:            2 classes
        countdown_tens:   10 classes
        countdown_ones:   10 classes
        status:           2 classes (has/doesn't have light)
        countdown_status: 2 classes (has/doesn't have countdown)
        stoppoint:        18 outputs (9 bins × (cls + reg))
    """

    def __init__(self, embed_dims=128, num_layers=3, num_heads=8):
        super().__init__()
        self.layers = nn.ModuleList([
            SparseTLDecoderLayer(embed_dims, num_heads)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dims)

        # Task heads
        self.color_head = nn.Linear(embed_dims, 4)
        self.blink_head = nn.Linear(embed_dims, 2)
        self.countdown_tens_head = nn.Linear(embed_dims, 10)
        self.countdown_ones_head = nn.Linear(embed_dims, 10)
        self.status_head = nn.Sequential(
            nn.Linear(embed_dims, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.countdown_status_head = nn.Sequential(
            nn.Linear(embed_dims, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )
        self.stoppoint_head = nn.Linear(embed_dims, 18)  # 9 bins × 2

    def forward(self, query_feature):
        """Process decoder output through TL head.

        Args:
            query_feature: [B, N, 128] from decoder final feature.

        Returns:
            Dict of predictions for each task.
        """
        x = query_feature
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)

        return {
            'tl_color': self.color_head(x),
            'tl_blink': self.blink_head(x),
            'tl_countdown_tens': self.countdown_tens_head(x),
            'tl_countdown_ones': self.countdown_ones_head(x),
            'tl_status': self.status_head(x),
            'tl_countdown_status': self.countdown_status_head(x),
            'tl_stoppoint': self.stoppoint_head(x),
        }
