"""
FPN_LSS Neck — Multi-scale feature fusion for Traffic Light detection.

Takes HENet backbone outputs (stages 0, 1, 2), aligns to a common
resolution (stage1 = H/8), concatenates, fuses with DSConv, then
upsamples 2× to produce the final neck output.

Input:  4 backbone stages (uses stages 0, 1, 2)
Output: [B*num_cams, 512, H/4, W/4] = [B*3, 512, 128, 256]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: DWConv + PWConv."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding,
                            groups=in_channels, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class FPN_LSS(nn.Module):
    """Feature Pyramid Network with Lift-Splat-Shoot style fusion.

    Aligns 3 backbone stages to stage1 resolution via interpolation,
    concatenates, fuses with DSConv, then upsamples 2×.

    Shape flow:
        stage0: [B*3,  64, H/4,  W/4]  → interp(0.5×) → [B*3,  64, H/8, W/8]
        stage1: [B*3, 128, H/8,  W/8]  → keep           → [B*3, 128, H/8, W/8]
        stage2: [B*3, 192, H/16, W/16] → interp(2×)     → [B*3, 192, H/8, W/8]
        concat: [B*3, 384, H/8, W/8]
        DSConv×2: [B*3, 1024, H/8, W/8]
        Upsample(2×): [B*3, 1024, H/4, W/4]
        DSConv + Conv1×1: [B*3, 512, H/4, W/4]
    """

    def __init__(self, in_channels: int = 384, out_channels: int = 512,
                 scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor

        # Fusion convolutions
        mid_channels = 1024
        self.conv = nn.Sequential(
            DepthwiseSeparableConv(in_channels, mid_channels, 3, 1, 1),
            DepthwiseSeparableConv(mid_channels, mid_channels, 3, 1, 1),
        )

        # Upsample block
        self.up_conv = nn.Sequential(
            DepthwiseSeparableConv(mid_channels, out_channels, 3, 1, 1),
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: list) -> torch.Tensor:
        """Fuse multi-scale backbone features.

        Args:
            features: List of 4 backbone outputs [stage0, stage1, stage2, stage3].
                      Uses stages 0, 1, 2 (index -4, -3, -2).

        Returns:
            Fused feature map [B*num_cams, out_channels, H/4, W/4].
        """
        # Take stages 0, 1, 2
        x0, x1, x2 = features[-4], features[-3], features[-2]

        # Align to stage1 resolution (H/8)
        target_h, target_w = x1.shape[2], x1.shape[3]
        x0_down = F.interpolate(x0, size=(target_h, target_w), mode='nearest')
        x2_up = F.interpolate(x2, size=(target_h, target_w), mode='nearest')

        # Concatenate and fuse
        x = torch.cat([x0_down, x1, x2_up], dim=1)  # [B*3, 384, H/8, W/8]
        x = self.conv(x)                             # [B*3, 1024, H/8, W/8]

        # Upsample 2×
        x = F.interpolate(x, scale_factor=self.scale_factor, mode='nearest')
        x = self.up_conv(x)                          # [B*3, 512, H/4, W/4]

        return x
