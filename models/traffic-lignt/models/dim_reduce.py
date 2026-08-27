"""Dimension reduction module: Conv1×1 (512 → 128) + BN + ReLU."""

import torch
import torch.nn as nn


class DimReduce(nn.Module):
    """Reduce FPN channel dimension from 512 to embed_dims (128).

    Input:  [B*num_cams, 512, H/4, W/4]
    Output: [B, num_cams, 128, H/4, W/4]
    """

    def __init__(self, in_channels: int = 512, out_channels: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, num_cams: int = 3) -> torch.Tensor:
        """Reduce channels and reshape to per-camera format.

        Args:
            x: [B*num_cams, 512, H, W]
            num_cams: Number of cameras.

        Returns:
            [B, num_cams, 128, H, W]
        """
        x = self.conv(x)  # [B*3, 128, H, W]
        B = x.shape[0] // num_cams
        x = x.reshape(B, num_cams, *x.shape[1:])  # [B, 3, 128, H, W]
        return x
