"""
HENet Backbone for Traffic Light detection.

A hierarchical efficient network that extracts multi-scale features from
multi-camera images.  The architecture consists of a 4× downsampling stem
followed by four stages with progressively increasing channel widths:

    Stem:    Conv(3→32, s=2) + Conv(32→64, s=2)  → [B*3, 64, H/4, W/4]
    Stage 0: GroupDWCB ×4                          → [B*3,  64, H/4,  W/4]
    S2DDown(64→128)                                → [B*3, 128, H/8,  W/8]
    Stage 1: GroupDWCB ×3                          → [B*3, 128, H/8,  W/8]
    S2DDown(128→192)                               → [B*3, 192, H/16, W/16]
    Stage 2: AltDWCB  ×8                           → [B*3, 192, H/16, W/16]
    S2DDown(192→384)                               → [B*3, 384, H/32, W/32]
    Stage 3: DWCB     ×6                           → [B*3, 384, H/32, W/32]

Input shape:  [B*num_cams, 3, 512, 1024]
Output: list of 4 feature maps [stage0, stage1, stage2, stage3]
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Basic building blocks
# ---------------------------------------------------------------------------

class DWCB(nn.Module):
    """Depth-Wise Convolution Block.

    DWConv(dim, k=3, groups=dim) → BN → PWConv(dim→dim*mlp_ratio) → Act
    → PWConv(dim*mlp_ratio→dim) → LayerScale + Residual
    """

    def __init__(self, dim: int, mlp_ratio: int = 2, init_layer_scale: float = 1e-5):
        super().__init__()
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.pw_conv1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw_conv2 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1, bias=False)
        self.layer_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * init_layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        out = self.dw_conv(x)
        out = self.bn(out)
        out = self.pw_conv1(out)
        out = self.act(out)
        out = self.pw_conv2(out)
        out = self.layer_scale * out
        return out + shortcut


class GroupDWCB(nn.Module):
    """Grouped Depth-Wise Convolution Block.

    Same as DWCB but Pointwise 1×1 convolutions use grouped convolution
    with ``group_width = 64``.
    """

    GROUP_WIDTH: int = 64

    def __init__(self, dim: int, mlp_ratio: int = 2, init_layer_scale: float = 1e-5):
        super().__init__()
        groups = max(1, dim // self.GROUP_WIDTH)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.pw_conv1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1, groups=groups, bias=False)
        self.act = nn.GELU()
        self.pw_conv2 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1, groups=groups, bias=False)
        self.layer_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * init_layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        out = self.dw_conv(x)
        out = self.bn(out)
        out = self.pw_conv1(out)
        out = self.act(out)
        out = self.pw_conv2(out)
        out = self.layer_scale * out
        return out + shortcut


class AltDWCB(nn.Module):
    """Alternating Depth-Wise Convolution Block.

    Uses two depth-wise convolutions with alternating (1,5) and (5,1)
    kernels to capture anisotropic spatial context.
    """

    def __init__(self, dim: int, mlp_ratio: int = 2, init_layer_scale: float = 1e-5):
        super().__init__()
        self.dw_conv1 = nn.Conv2d(dim, dim, kernel_size=(1, 5), padding=(0, 2), groups=dim, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.dw_conv2 = nn.Conv2d(dim, dim, kernel_size=(5, 1), padding=(2, 0), groups=dim, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.pw_conv1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.pw_conv2 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1, bias=False)
        self.layer_scale = nn.Parameter(torch.ones(1, dim, 1, 1) * init_layer_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        out = self.dw_conv1(x)
        out = self.bn1(out)
        out = self.dw_conv2(out)
        out = self.bn2(out)
        out = self.pw_conv1(out)
        out = self.act(out)
        out = self.pw_conv2(out)
        out = self.layer_scale * out
        return out + shortcut


class S2DDown(nn.Module):
    """Spatial 2D downsampling: Conv2d(in, out, k=2, s=2). Halves spatial dims."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------------------------------------------------------------------------
# Block registry
# ---------------------------------------------------------------------------

_BLOCK_REGISTRY = {
    "DWCB": DWCB,
    "GroupDWCB": GroupDWCB,
    "AltDWCB": AltDWCB,
}


# ---------------------------------------------------------------------------
# HENet Backbone
# ---------------------------------------------------------------------------

class HENet(nn.Module):
    """Hierarchical Efficient Network backbone.

    Produces four multi-scale feature maps from multi-camera images.

    Shape flow (input [B*3, 3, 512, 1024]):
        Stem:    → [B*3, 64, 128, 256]   (H/4)
        Stage 0: → [B*3, 64, 128, 256]   (H/4)  ★ output[0]
        S2DDown: → [B*3, 128, 64, 128]   (H/8)
        Stage 1: → [B*3, 128, 64, 128]   (H/8)  ★ output[1]
        S2DDown: → [B*3, 192, 32, 64]    (H/16)
        Stage 2: → [B*3, 192, 32, 64]    (H/16) ★ output[2]
        S2DDown: → [B*3, 384, 16, 32]    (H/32)
        Stage 3: → [B*3, 384, 16, 32]    (H/32) ★ output[3]
    """

    def __init__(
        self,
        in_channels: int = 3,
        block_nums: list = None,
        embed_dims: list = None,
        mlp_ratios: list = None,
        block_cls_names: list = None,
    ):
        super().__init__()

        if block_nums is None:
            block_nums = [4, 3, 8, 6]
        if embed_dims is None:
            embed_dims = [64, 128, 192, 384]
        if mlp_ratios is None:
            mlp_ratios = [2, 2, 2, 3]
        if block_cls_names is None:
            block_cls_names = ["GroupDWCB", "GroupDWCB", "AltDWCB", "DWCB"]

        # Stem: 4× spatial downsample
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Stage 0: no internal downsampling (output at H/4)
        self.stage0 = nn.Sequential(*[
            _BLOCK_REGISTRY[block_cls_names[0]](embed_dims[0], mlp_ratios[0])
            for _ in range(block_nums[0])
        ])

        # Transition 0→1 + Stage 1
        self.down01 = S2DDown(embed_dims[0], embed_dims[1])
        self.stage1 = nn.Sequential(*[
            _BLOCK_REGISTRY[block_cls_names[1]](embed_dims[1], mlp_ratios[1])
            for _ in range(block_nums[1])
        ])

        # Transition 1→2 + Stage 2
        self.down12 = S2DDown(embed_dims[1], embed_dims[2])
        self.stage2 = nn.Sequential(*[
            _BLOCK_REGISTRY[block_cls_names[2]](embed_dims[2], mlp_ratios[2])
            for _ in range(block_nums[2])
        ])

        # Transition 2→3 + Stage 3
        self.down23 = S2DDown(embed_dims[2], embed_dims[3])
        self.stage3 = nn.Sequential(*[
            _BLOCK_REGISTRY[block_cls_names[3]](embed_dims[3], mlp_ratios[3])
            for _ in range(block_nums[3])
        ])

    def forward(self, x: torch.Tensor) -> list:
        """Extract multi-scale features.

        Args:
            x: [B*num_cams, 3, H, W]

        Returns:
            List of 4 feature maps:
                feat0: [B*3,  64, H/4,  W/4]
                feat1: [B*3, 128, H/8,  W/8]
                feat2: [B*3, 192, H/16, W/16]
                feat3: [B*3, 384, H/32, W/32]
        """
        x = self.stem(x)          # [B*3, 64, H/4, W/4]

        feat0 = self.stage0(x)    # [B*3, 64, H/4, W/4]

        x = self.down01(feat0)    # [B*3, 128, H/8, W/8]
        feat1 = self.stage1(x)    # [B*3, 128, H/8, W/8]

        x = self.down12(feat1)    # [B*3, 192, H/16, W/16]
        feat2 = self.stage2(x)    # [B*3, 192, H/16, W/16]

        x = self.down23(feat2)    # [B*3, 384, H/32, W/32]
        feat3 = self.stage3(x)    # [B*3, 384, H/32, W/32]

        return [feat0, feat1, feat2, feat3]
