"""
Lightweight ResNet-style backbone for parking spot detection.

Extracts multi-scale features from surround-view fisheye camera images.
Adapted for Ascend NPU compatibility.
"""

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Basic residual block with two 3x3 convolutions."""

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNetBackbone(nn.Module):
    """ResNet34-style backbone for multi-scale feature extraction.

    Args:
        in_channels: Input image channels (3 for RGB).
        layers: Number of blocks per stage [3, 4, 6, 3] for ResNet34.
        channels: Output channels per stage [64, 128, 256, 512].
    """

    def __init__(self, in_channels=3, layers=None, channels=None):
        super().__init__()
        if layers is None:
            layers = [3, 4, 6, 3]
        if channels is None:
            channels = [64, 128, 256, 512]

        self.in_planes = channels[0]

        # Stem: 7x7 conv + BN + ReLU + MaxPool
        self.conv1 = nn.Conv2d(
            in_channels, channels[0], kernel_size=7,
            stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 1: stride=1, resolution /4
        self.layer1 = self._make_stage(channels[0], layers[0], stride=1)

        # Stage 2: stride=2, resolution /8
        self.layer2 = self._make_stage(channels[1], layers[1], stride=2)

        # Stage 3: stride=2, resolution /16
        self.layer3 = self._make_stage(channels[2], layers[2], stride=2)

        # Stage 4: stride=2, resolution /32
        self.layer4 = self._make_stage(channels[3], layers[3], stride=2)

        self.out_channels = channels

    def _make_stage(self, out_channels, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_planes != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

        layers = [BasicBlock(self.in_planes, out_channels, stride, downsample)]
        self.in_planes = out_channels
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        """Extract multi-scale features.

        Args:
            x: [B, 3, H, W] input images.

        Returns:
            List of 4 feature maps at strides [4, 8, 16, 32].
        """
        x = self.relu(self.bn1(self.conv1(x)))   # stride 2
        x = self.maxpool(x)                       # stride 4

        c1 = self.layer1(x)   # stride 4
        c2 = self.layer2(c1)  # stride 8
        c3 = self.layer3(c2)  # stride 16
        c4 = self.layer4(c3)  # stride 32

        return [c1, c2, c3, c4]
