"""
Refinement module for Traffic Light detection.

Predicts anchor position offsets and multi-task classification outputs:
- 3D position offset [B, N, 3]
- Traffic light type [B, N, 17]
- Color [B, N, 5]
- Blink state [B, N, 2]
- Countdown status [B, N, 2]
- Countdown ones digit [B, N, 10]
- Countdown tens digit [B, N, 10]
"""

import torch
import torch.nn as nn


class Scale(nn.Module):
    """Learnable per-element scale parameter."""

    def __init__(self, init_values):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(init_values, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


def _make_mlp_head(embed_dims, out_dims, num_hidden=1):
    """Build a classification/regression head: Linear→ReLU→LN × N → Linear."""
    layers = []
    for _ in range(num_hidden):
        layers.extend([
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
        ])
    layers.append(nn.Linear(embed_dims, out_dims))
    return nn.Sequential(*layers)


class RefinementModule(nn.Module):
    """Sparse4d3DKeyPointsRefinementModule for Traffic Light.

    Takes instance features and anchor positions, predicts:
    - Position offset (added to anchor)
    - Multi-task classification outputs
    """

    def __init__(self, embed_dims=128, num_cls=17, num_color=5, num_blink=2,
                 num_countdown_status=2, num_countdown_ones=10,
                 num_countdown_tens=10):
        super().__init__()
        self.embed_dims = embed_dims

        # Regression branch: predict 3D offset
        self.reg_layers = nn.Sequential(
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, embed_dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(embed_dims),
            nn.Linear(embed_dims, 3),
            Scale([1.0, 1.0, 1.0]),
        )

        # Classification heads
        self.cls_layers = _make_mlp_head(embed_dims, num_cls)
        self.color_layers = _make_mlp_head(embed_dims, num_color)
        self.blink_layers = _make_mlp_head(embed_dims, num_blink)
        self.countdown_status_layers = _make_mlp_head(embed_dims, num_countdown_status)
        self.countdown_ones_layers = _make_mlp_head(embed_dims, num_countdown_ones)
        self.countdown_tens_layers = _make_mlp_head(embed_dims, num_countdown_tens)

    def forward(self, instance_feature, anchor, anchor_embed):
        """Predict refined anchor and multi-task outputs.

        Args:
            instance_feature: [B, N, 128]
            anchor: [B, N, 3]
            anchor_embed: [B, N, 128]

        Returns:
            Tuple of (new_anchor, cls, color, blink, countdown_status,
                      countdown_ones, countdown_tens)
        """
        # Regression: position offset
        feat_reg = instance_feature + anchor_embed
        offset = self.reg_layers(feat_reg)           # [B, N, 3]
        new_anchor = anchor + offset                  # [B, N, 3]

        # Classification heads (all use instance_feature directly)
        cls = self.cls_layers(instance_feature)       # [B, N, 17]
        color = self.color_layers(instance_feature)   # [B, N, 5]
        blink = self.blink_layers(instance_feature)   # [B, N, 2]
        cd_status = self.countdown_status_layers(instance_feature)   # [B, N, 2]
        cd_ones = self.countdown_ones_layers(instance_feature)       # [B, N, 10]
        cd_tens = self.countdown_tens_layers(instance_feature)       # [B, N, 10]

        return new_anchor, cls, color, blink, cd_status, cd_ones, cd_tens
