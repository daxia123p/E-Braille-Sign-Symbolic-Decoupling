#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified Sequence Recognizer Factory & Classifier Interfaces (src/models/recognizer.py).

Exposes `build_sequence_recognizer(arch, num_classes)` across all four sequence
backbones (`matched_crnn`, `ebraillenet`, `svtr_tiny`, `vitstr_tiny`) alongside the
`SequenceRecognizer` alias and standalone `BrailleCellRecognizer` classifier.
"""

import torch
import torch.nn as nn

from .crnn import EBrailleNet, MatchedBaselineCRNN, DotGridAttentionResidual, StandardConvResidual
from .str_transformers import SVTRTiny, ViTSTRTiny

__all__ = [
    "EBrailleNet",
    "MatchedBaselineCRNN",
    "DotGridAttentionResidual",
    "StandardConvResidual",
    "SVTRTiny",
    "ViTSTRTiny",
    "SequenceRecognizer",
    "build_sequence_recognizer",
    "BrailleCellRecognizer",
]

SequenceRecognizer = EBrailleNet


def build_sequence_recognizer(arch: str, num_classes: int = 65) -> nn.Module:
    """Instantiate a sequence recognition backbone by canonical name."""
    if arch == "matched_crnn":
        return MatchedBaselineCRNN(num_classes=num_classes, hidden_size=256)
    if arch == "ebraillenet":
        return EBrailleNet(num_classes=num_classes, hidden_size=256)
    if arch == "svtr_tiny":
        return SVTRTiny(num_classes=num_classes, max_w=384, d_model=256, nhead=8, num_layers=4, dropout=0.1)
    if arch == "vitstr_tiny":
        return ViTSTRTiny(num_classes=num_classes, max_w=384, d_model=256, nhead=8, num_layers=4, dropout=0.1)
    raise ValueError(f"Unknown sequence architecture: {arch!r}")


class BrailleCellRecognizer(nn.Module):
    """Lightweight single-cell CNN classifier baseline (default 62 classes matching vocab62.json)."""

    def __init__(self, num_classes: int = 62):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = torch.flatten(self.features(x), 1)
        return self.classifier(feat)
