"""
Default configuration for the Parking Spot detection model.

Architecture: Image Feature Extraction → BEV → Query-based Detection Decoder
Following Sparse4D / Deformable DETR paradigm with iterative refinement.

输出格式 (每层 Decoder 输出，堆叠后):
  - cls_logits: [4, B, 64, 3] 分类 logits (平行/垂直/倾斜)
  - occ_logits: [4, B, 64, 2] 占用 logits (占用/空闲)
  - fuzzy_logits: [4, B, 64, 2] 模糊 logits (清晰/模糊)
  - coords: [4, B, 64, 8] sigmoid 归一化坐标 (4角点×2)
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """Model architecture hyperparameters."""

    # Image
    num_cams: int = 4
    img_h: int = 480
    img_w: int = 640

    # Backbone (ResNet34)
    backbone_in_channels: int = 3
    backbone_layers: List[int] = field(default_factory=lambda: [3, 4, 6, 3])
    backbone_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 512])

    # Neck (FPN)
    neck_in_channels: int = 512
    neck_out_channels: int = 256

    # BEV Encoder
    bev_h: int = 100
    bev_w: int = 100
    bev_embed_dims: int = 256
    bev_range: List[float] = field(
        default_factory=lambda: [-30.0, -15.0, -3.0, 30.0, 15.0, 3.0]
    )

    # Query-based Detection
    embed_dims: int = 256
    num_query: int = 64              # 64 个可学习查询
    num_decoder_layers: int = 4      # 4 层 Decoder
    num_heads: int = 8               # 注意力头数
    num_reg_fcs: int = 2             # 回归分支 FC 层数

    # Anchor
    anchor_dim: int = 6              # [cx, cy, cz, w, h, yaw]
    coord_dim: int = 8               # 4角点 × 2 (x, y)

    # Output dimensions
    num_cls: int = 3                 # 平行/垂直/倾斜
    num_occupancy: int = 2           # 占用/空闲
    num_fuzzy: int = 2               # 清晰/模糊

    # Inference
    score_threshold: float = 0.3
    num_output: int = 20

    # Deformable Attention
    num_points: int = 4


@dataclass
class TrainConfig:
    """Training hyperparameters."""

    lr: float = 1e-4
    weight_decay: float = 0.01
    max_epochs: int = 10
    batch_size: int = 2
    grad_clip: float = 5.0
    warmup_iters: int = 200

    # Loss weights
    loss_cls_weight: float = 2.0
    loss_coord_weight: float = 5.0
    loss_occupancy_weight: float = 2.0
    loss_fuzzy_weight: float = 1.0

    # Auxiliary loss decay
    aux_loss_decay: float = 0.5


@dataclass
class Config:
    """Top-level configuration container."""
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def get_config() -> Config:
    return Config()
