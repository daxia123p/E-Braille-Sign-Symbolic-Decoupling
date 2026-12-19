#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Braille Sequence Recognition Backbone Networks (src/models/crnn.py).

Defines:
1. DotGridAttentionResidual: Directional residual gating block (3x1 and 1x3 depthwise kernels).
2. StandardConvResidual: Matched 3x3 isotropic residual convolution block.
3. EBrailleNet: 4-stage VGG CNN + DotGridAttentionResidual + 2-layer BiLSTM CTC network.
4. MatchedBaselineCRNN: Identical backbone and BiLSTM replacing DotGridAttentionResidual with StandardConvResidual.
5. BaselineCRNN: Lightweight VGG + BiLSTM baseline.
6. load_ebraillenet / ctc_greedy_decode: Checkpoint loading and greedy CTC decoding helpers.
"""

import os
import json
import torch
import torch.nn as nn

try:
    from ..utils.decoder import ctc_greedy_decode_batch
    from ..utils.ueb_translator import IDX2CELL, NUM_CELL_CLASSES
except ImportError:
    from utils.decoder import ctc_greedy_decode_batch
    from utils.ueb_translator import IDX2CELL, NUM_CELL_CLASSES

class DotGridAttentionResidual(nn.Module):
    """带残差直连 (Residual Shortcut) 的盲文 2x3 网格空间注意力"""
    def __init__(self, in_channels=256):
        super(DotGridAttentionResidual, self).__init__()
        self.conv_h = nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1), padding=(1, 0), groups=in_channels)
        self.conv_w = nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1), groups=in_channels)
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        h_attn = self.conv_h(x)
        w_attn = self.conv_w(x)
        attn = self.proj(h_attn + w_attn)
        return x + self.gamma * (x * attn)

class EBrailleNet(nn.Module):
    """
    E-BrailleNet: CNN-BiLSTM sequence recognizer with DotGridAttentionResidual.
    Accepts (B, 3, 32, W) inputs and emits (T, B, num_classes) CTC logits.
    """
    def __init__(self, num_classes=62, hidden_size=256, **kwargs):
        super(EBrailleNet, self).__init__()
        if 'num_class' in kwargs:
            num_classes = kwargs['num_class']
        if 'nh' in kwargs:
            hidden_size = kwargs['nh']
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        
        # 1. 卷积特征提取主干 (4 阶段下采样)
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 16 x 64
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> 8 x 32
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> 4 x 32 (保留高度高分辨率)
        )
        
        # 2. 盲文 2x3 网格方向门控注意力
        self.grid_attn = DotGridAttentionResidual(in_channels=256)
        
        # 3. 维度压缩过渡层 (沿高度从 4 压缩为 1)
        self.head = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),  # -> 2 x 32
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),  # -> 1 x 31
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        
        # 4. 双向 LSTM 序列建模
        self.rnn = nn.Sequential(
            nn.LSTM(512, hidden_size, bidirectional=True, batch_first=True),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LSTM(hidden_size, hidden_size, bidirectional=True, batch_first=True)
        )
        
        # 5. 分类输出层
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.size(2) != 32:
            raise ValueError(f"Expected 4D input (B, C, 32, W), got {tuple(x.shape)}")
        features = self.conv(x)
        features = self.grid_attn(features)
        features = self.head(features).squeeze(2).permute(0, 2, 1)  # -> (B, 31, 512)
        
        self.rnn[0].flatten_parameters()
        self.rnn[2].flatten_parameters()
        out, _ = self.rnn[0](features)
        out = self.rnn[1](out)
        out, _ = self.rnn[2](out)
        logits = self.fc(out)  # -> (B, 31, num_classes)
        return logits.permute(1, 0, 2)  # -> (T=31, B, num_classes) 为 CTC loss 格式

class StandardConvResidual(nn.Module):
    """Isotropic 3x3 residual convolution block matched as the ablation counterpart to DotGridAttentionResidual."""

    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MatchedBaselineCRNN(nn.Module):
    """
    CNN-BiLSTM sequence recognizer sharing the identical conv stem, head, BiLSTM,
    and FC head of EBrailleNet, using StandardConvResidual in place of DotGridAttentionResidual.
    """

    def __init__(self, num_classes: int = 65, hidden_size: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.grid_attn = StandardConvResidual(in_channels=256)
        self.head = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.Sequential(
            nn.LSTM(512, hidden_size, bidirectional=True, batch_first=True),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LSTM(hidden_size, hidden_size, bidirectional=True, batch_first=True),
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(2) != 32:
            raise ValueError(f"Expected 4D input (B, C, 32, W), got {tuple(x.shape)}")
        features = self.conv(x)
        features = self.grid_attn(features)
        features = self.head(features).squeeze(2).permute(0, 2, 1)
        self.rnn[0].flatten_parameters()
        self.rnn[2].flatten_parameters()
        out, _ = self.rnn[0](features)
        out = self.rnn[1](out)
        out, _ = self.rnn[2](out)
        logits = self.fc(out)
        return logits.permute(1, 0, 2)


# 向后兼容别名
BrailleCRNN = EBrailleNet

class BaselineCRNN(nn.Module):
    """经典 CRNN 基线对比模型"""
    def __init__(self, in_channels=3, num_classes=62, nh=256, **kwargs):
        if 'num_class' in kwargs:
            num_classes = kwargs['num_class']
        if 'img_channel' in kwargs:
            in_channels = kwargs['img_channel']
        super(BaselineCRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True)
        )
        self.rnn = nn.Sequential(
            nn.LSTM(512, nh, bidirectional=True, batch_first=True),
            nn.Linear(nh * 2, nh),
            nn.LSTM(nh, nh, bidirectional=True, batch_first=True)
        )
        self.fc = nn.Linear(nh * 2, num_classes)

    def forward(self, x):
        if x.ndim != 4 or x.size(2) != 32:
            raise ValueError(f"Expected 4D input (B, C, 32, W), got {tuple(x.shape)}")
        features = self.conv(x).squeeze(2).permute(0, 2, 1)
        self.rnn[0].flatten_parameters()
        self.rnn[2].flatten_parameters()
        out, _ = self.rnn[0](features)
        out = self.rnn[1](out)
        out, _ = self.rnn[2](out)
        logits = self.fc(out)
        return logits.permute(1, 0, 2)

def load_ebraillenet(weight_path, vocab_path=None, device="cpu"):
    """Load EBrailleNet checkpoint and matching token vocabulary (auto-detecting 65-cell vs 62-English head)."""
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    ckpt = torch.load(weight_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    fc_w = state_dict.get("fc.weight")
    inferred_classes = int(fc_w.shape[0]) if fc_w is not None else None

    if inferred_classes == NUM_CELL_CLASSES:
        num_classes = NUM_CELL_CLASSES
        idx2char = dict(IDX2CELL)
    else:
        if vocab_path is None:
            curr_dir = os.path.dirname(os.path.abspath(__file__))
            vocab_path = os.path.join(curr_dir, "vocab62.json")
        num_classes = inferred_classes or 62
        idx2char = {}
        if os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                v_data = json.load(f)
            num_classes = v_data.get("num_classes", num_classes)
            idx2char = {int(k): v for k, v in v_data.get("idx2char", {}).items()}

    model = EBrailleNet(num_classes=num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, idx2char

def ctc_greedy_decode(logits, idx2char):
    """
    CTC 贪婪解码算子
    - logits: Shape [T, B, num_classes]
    - idx2char: 字典映射 index -> char (0 留作 blank)
    """
    return ctc_greedy_decode_batch(logits, idx2char)
