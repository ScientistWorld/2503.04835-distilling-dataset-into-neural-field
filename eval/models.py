from __future__ import annotations

import torch
from torch import nn


class ConvNet(nn.Module):
    """Small ConvNet used for DM feature matching and synthetic-set evaluation."""

    def __init__(self, num_classes: int = 10, width: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.GroupNorm(8, width * 2),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(width * 2, width * 2, 3, padding=1),
            nn.GroupNorm(8, width * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 2, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x))
