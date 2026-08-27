"""Anchor encoder for 3D keypoints in the traffic light detection model.

Encodes 3D spatial coordinates into high-dimensional position embeddings
via MLP layers, matching the Sparse4d3DKeyPointsEncoder from the Wiki report.
"""

import torch
import torch.nn as nn


class Sparse4d3DKeyPointsEncoder(nn.Module):
    """Encodes 3D anchor positions into learned embeddings.

    Architecture:
        pos_fc:    Linear(3→128)→ReLU→LN + [Linear(128→128)→ReLU→LN] × 3
        output_fc: [Linear(128→128)→ReLU→LN] × 4  (with residual)

    Args:
        embed_dims: Dimension of the output embedding (default 128).
    """

    def __init__(self, embed_dims=128):
        super().__init__()
        self.embed_dims = embed_dims

        # pos_fc: first layer maps 3→128, then 3 more 128→128 layers
        pos_layers = [nn.Linear(3, embed_dims), nn.ReLU(inplace=True), nn.LayerNorm(embed_dims)]
        for _ in range(3):
            pos_layers.extend([nn.Linear(embed_dims, embed_dims), nn.ReLU(inplace=True), nn.LayerNorm(embed_dims)])
        self.pos_fc = nn.Sequential(*pos_layers)

        # output_fc: 4 residual blocks, each = Linear→ReLU→LN
        self.output_blocks = nn.ModuleList()
        for _ in range(4):
            self.output_blocks.append(nn.Sequential(
                nn.Linear(embed_dims, embed_dims),
                nn.ReLU(inplace=True),
                nn.LayerNorm(embed_dims),
            ))

    def forward(self, points_3d):
        """Encode 3D points into anchor embeddings.

        Args:
            points_3d: [B, N, 3]

        Returns:
            anchor_embed: [B, N, embed_dims]
        """
        out = self.pos_fc(points_3d)        # [B, N, 128]
        for block in self.output_blocks:
            out = out + block(out)           # residual
        return out
