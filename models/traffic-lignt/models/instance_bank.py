"""Instance bank: initializes detection queries (anchors + learnable features)."""

import torch
import torch.nn as nn


class KeyPointsInstanceBank(nn.Module):
    """Manages 32 sparse query points for traffic light detection.

    Each query consists of:
    - det_anchor  [B, 32, 3]:   3D spatial position (kmeans init, fixed)
    - det_feature [B, 32, 128]: learnable semantic embedding (nn.Parameter)

    In production, anchors come from kmeans clustering on training data.
    Here we initialize with plausible random positions.
    """

    def __init__(self, num_anchor: int = 32, embed_dims: int = 128):
        super().__init__()
        self.num_anchor = num_anchor
        self.embed_dims = embed_dims

        # Anchor positions: simulate kmeans centers
        # x: [20, 100] (forward distance in meters)
        # y: [-5, 5]   (lateral position)
        # z: [1, 5]    (height)
        anchor_init = torch.zeros(num_anchor, 3)
        anchor_init[:, 0] = torch.linspace(20, 100, num_anchor)
        anchor_init[:, 1] = torch.linspace(-5, 5, num_anchor).repeat(
            num_anchor // 4 + 1
        )[:num_anchor]
        anchor_init[:, 2] = torch.linspace(1, 5, num_anchor)
        self.register_buffer("anchor", anchor_init)  # [32, 3]

        # Learnable semantic features
        self.feature = nn.Parameter(torch.randn(num_anchor, embed_dims) * 0.01)

    def forward(self, batch_size: int):
        """Return expanded anchors and features for the batch.

        Returns:
            det_anchor:  [B, num_anchor, 3]
            det_feature: [B, num_anchor, embed_dims]
        """
        det_anchor = self.anchor.unsqueeze(0).expand(batch_size, -1, -1)
        det_feature = self.feature.unsqueeze(0).expand(batch_size, -1, -1)
        return det_anchor, det_feature
