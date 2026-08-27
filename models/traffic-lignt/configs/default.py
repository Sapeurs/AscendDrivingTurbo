"""
Default configuration for the Traffic Light detection model.

Defines all hyperparameters for model architecture and training.
"""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""

    # Image
    num_cams: int = 3
    img_h: int = 512
    img_w: int = 1024

    # Backbone (HENet)
    backbone_in_channels: int = 3
    block_nums: List[int] = field(default_factory=lambda: [4, 3, 8, 6])
    embed_dims: List[int] = field(default_factory=lambda: [64, 128, 192, 384])
    mlp_ratios: List[int] = field(default_factory=lambda: [2, 2, 2, 3])
    block_cls: List[str] = field(
        default_factory=lambda: ["GroupDWCB", "GroupDWCB", "AltDWCB", "DWCB"]
    )

    # Neck (FPN_LSS)
    neck_in_channels: int = 384  # 64 + 128 + 192
    neck_out_channels: int = 512
    neck_scale_factor: int = 2

    # Dim Reduce
    fvp_embed_dims: int = 128

    # Detection Head
    embed_dims_head: int = 128
    num_decoder: int = 4
    num_single_frame_decoder: int = 1
    num_groups: int = 8
    num_anchor: int = 32
    num_temp_instances: int = 32
    num_pts: int = 1

    # Classification
    num_cls: int = 17          # 灯型 (traffic light type)
    num_color: int = 5         # 颜色 (color)
    num_blink: int = 2         # 闪烁 (blink)
    num_countdown_status: int = 2
    num_countdown_ones: int = 10
    num_countdown_tens: int = 10

    # SparseTLHead
    tl_decoder_layers: int = 3
    tl_query_num: int = 7
    attr_query_num: int = 1

    # Inference
    score_threshold: float = 0.1
    num_output: int = 32


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    lr: float = 5e-5
    weight_decay: float = 0.01
    max_epochs: int = 5
    batch_size: int = 1
    grad_clip: float = 5.0
    warmup_iters: int = 500

    # Loss weights
    loss_cls_weight: float = 5.0
    loss_attr_weight: float = 3.0          # color
    loss_blink_weight: float = 3.0
    loss_countdown_status_weight: float = 3.0
    loss_countdown_ones_weight: float = 3.0
    loss_countdown_tens_weight: float = 3.0
    loss_points_weight: float = 0.25
    loss_tl_head_weight: float = 1.0


@dataclass
class Config:
    """Top-level configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def get_config() -> Config:
    """Create and return a default Config instance."""
    return Config()
