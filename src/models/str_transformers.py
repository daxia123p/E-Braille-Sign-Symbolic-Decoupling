#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dependency-Free Modern Non-RNN Scene Text / Braille Recognition Transformers
==============================================================================

Pure PyTorch implementations (zero timm / einops dependencies):
1. ViTSTRTiny: Pure 2D-Patch Vision Transformer sequence recognizer (no Conv stem, no RNN).
2. SVTRTiny:   Hierarchical Local-Global Single Visual Model (no BiLSTM), following Du et al. (IJCAI 2022).

Both accept (B, 3, 32, W) tensors (W in {128, 384}) and return CTC logits of shape (T=W//4, B, num_classes).
"""

import torch
import torch.nn as nn


class ViTSTRTiny(nn.Module):
    """
    Pure 2D-Patch Vision Transformer Sequence Recognizer (no Conv stem, no BiLSTM).
    Maps (B, 3, 32, W) -> 8x4 patches (4, W//4) -> 2D factorized positional embeddings
    -> 4-layer Pre-LN TransformerEncoder -> vertical collapse -> (T=W//4, B, num_classes).
    """

    def __init__(
        self,
        num_classes: int = 65,
        max_w: int = 384,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.max_w = max_w
        self.d_model = d_model
        self.h_grid = 4
        self.max_w_grid = max_w // 4

        self.patch_embed = nn.Conv2d(3, d_model, kernel_size=(8, 4), stride=(8, 4))
        self.row_embed = nn.Parameter(torch.zeros(1, d_model, self.h_grid, 1))
        self.col_embed = nn.Parameter(torch.zeros(1, d_model, 1, self.max_w_grid))
        nn.init.trunc_normal_(self.row_embed, std=0.02)
        nn.init.trunc_normal_(self.col_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.vert_collapse = nn.Linear(self.h_grid * d_model, d_model)
        self.act = nn.GELU()
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(2) != 32 or x.size(3) > self.max_w:
            raise ValueError(f"Expected 4D input (B, 3, 32, W<={self.max_w}), got {tuple(x.shape)}")
        p = self.patch_embed(x)  # (B, D, 4, W//4)
        b, d, hg, wg = p.shape
        p = p + self.row_embed[:, :, :hg, :] + self.col_embed[:, :, :, :wg]
        seq = p.permute(0, 2, 3, 1).reshape(b, hg * wg, d)  # (B, 4*T, D)
        seq = self.norm(self.encoder(seq))
        seq_2d = seq.reshape(b, hg, wg, d).permute(0, 2, 1, 3).reshape(b, wg, hg * d)
        feat_1d = self.act(self.vert_collapse(seq_2d))  # (B, T, D)
        logits = self.fc(feat_1d)  # (B, T, C)
        return logits.permute(1, 0, 2)  # (T, B, C)


class LocalConvMixerBlock(nn.Module):
    """SVTR local dot-neighborhood mixing block: depthwise 3x3 + BN + 1x1 MLP with residual."""

    def __init__(self, dim: int, mlp_ratio: int = 2, dropout: float = 0.05):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * mlp_ratio, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv2d(dim * mlp_ratio, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.dw(x))
        h = self.pw2(self.drop(self.act(self.pw1(h))))
        return x + h


class SVTRTiny(nn.Module):
    """
    Single Visual Model for Scene Text / Braille Recognition (SVTR-Tiny style, zero BiLSTM).
    - Overlapping 2-stage Conv Patch Embedding: (3, 32, W) -> (64, 16, W/2) -> (128, 8, W/4)
    - Stage 1 (Local Dot-Lattice Mixing): 2x LocalConvMixerBlock(128) -> (192, 4, W/4)
      + 2x LocalConvMixerBlock(192) -> Height Collapse Conv((4, 1)) -> (D, 1, W/4)
    - Stage 2 (Global Sequence Self-Attention): 1D pos embed + 4 Pre-LN Transformer blocks
    - Linear CTC head -> (T=W//4, B, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 65,
        max_w: int = 384,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.max_w = max_w
        self.d_model = d_model

        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.local_stage1 = nn.Sequential(
            LocalConvMixerBlock(128),
            LocalConvMixerBlock(128),
            nn.Conv2d(128, 192, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            LocalConvMixerBlock(192),
            LocalConvMixerBlock(192),
            nn.Conv2d(192, d_model, kernel_size=(4, 1), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, max_w // 4, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.global_mixer = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(2) != 32 or x.size(3) > self.max_w:
            raise ValueError(f"Expected 4D input (B, 3, 32, W<={self.max_w}), got {tuple(x.shape)}")
        f = self.patch_embed(x)  # (B, 128, 8, W//4)
        f = self.local_stage1(f)  # (B, D, 1, W//4)
        seq = f.squeeze(2).permute(0, 2, 1)  # (B, T=W//4, D)
        t = seq.size(1)
        seq = seq + self.pos_embed[:, :t, :]
        seq = self.norm(self.global_mixer(seq))
        logits = self.fc(seq)  # (B, T, C)
        return logits.permute(1, 0, 2)  # (T, B, C)
