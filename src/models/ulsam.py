#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ultra-Lightweight Subspace Attention Module (ULSAM) [Saini et al., WACV 2020].

Partitions feature channels into K subspaces, computes depthwise/pointwise spatial
softmax attention maps per subspace, and applies a residual skip connection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SubSpaceAttention(nn.Module):
    """Per-subspace spatial attention block using 1x1 depthwise, 3x3 max-pool, and spatial softmax."""

    def __init__(self, num_channels: int):
        super().__init__()
        self.dw_conv = nn.Conv2d(num_channels, num_channels, kernel_size=1, groups=num_channels, bias=False)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.pw_conv = nn.Conv2d(num_channels, 1, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(1)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        attn = self.relu1(self.bn1(self.dw_conv(x)))
        attn = self.max_pool(attn)
        attn = self.relu2(self.bn2(self.pw_conv(attn)))
        attn = F.softmax(attn.view(b, 1, -1), dim=-1).view(b, 1, h, w)
        return x * attn


class ULSAM(nn.Module):
    """Multi-subspace attention module with strict static input channel validation."""

    def __init__(self, c1: int = 128, c2: int = None, num_subspaces: int = 4):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2) if c2 is not None else self.c1
        if self.c1 <= 0:
            raise ValueError(f"ULSAM requires positive input channels, got {self.c1}")
        if self.c2 != self.c1:
            raise ValueError(f"ULSAM residual output channels c2 ({self.c2}) must equal c1 ({self.c1})")

        self.num_subspaces = int(num_subspaces)
        if self.c1 % self.num_subspaces != 0:
            self.num_subspaces = 1

        self.subspace_dim = self.c1 // self.num_subspaces
        self.subspace_attentions = nn.ModuleList([
            SubSpaceAttention(self.subspace_dim) for _ in range(self.num_subspaces)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_c = x.shape[1]
        if in_c != self.c1:
            raise ValueError(f"ULSAM expected {self.c1} input channels, got {in_c}")
        sub_x = torch.chunk(x, self.num_subspaces, dim=1)
        out = torch.cat([attn(sub) for attn, sub in zip(self.subspace_attentions, sub_x)], dim=1)
        return x + out
