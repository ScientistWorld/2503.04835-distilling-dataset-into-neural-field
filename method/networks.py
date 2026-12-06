"""ConvNetD3: the standard dataset-distillation ConvNet (3 blocks of 128-filter 3x3 conv,
instance norm, ReLU, 2x2 average pooling, then a linear classifier)."""

from __future__ import annotations

import torch
from torch import nn


class ConvNet(nn.Module):
    def __init__(self, num_classes: int = 10, width: int = 128, depth: int = 3, channels: int = 3, image_size: int = 32):
        super().__init__()
        layers: list[nn.Module] = []
        in_ch, size = channels, image_size
        for _ in range(depth):
            layers += [
                nn.Conv2d(in_ch, width, kernel_size=3, padding=1),
                nn.GroupNorm(width, width, affine=True),
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ]
            in_ch, size = width, size // 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(width * size * size, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))
