#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
深度可分离卷积与门控注意力 Block (src/models/gbc.py)

包含:
1. Bottleneck_GBC: 深度可分离卷积 (Depthwise Conv 3x3 + Pointwise Conv 1x1) + 空间通道门控滤波。
2. C3k2_GBC: 继承 C2f 的 GBC 门控特征抽取模块 (自带纯 PyTorch 优雅回退，解耦 ultralytics 依赖)。
"""

import torch
import torch.nn as nn

try:
    from ultralytics.nn.modules.block import C2f
    from ultralytics.nn.modules.conv import Conv
except ImportError:
    # 纯 PyTorch 优雅回退实现
    def autopad(k, p=None, d=1):
        if d > 1:
            k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
        if p is None:
            p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
        return p

    class Conv(nn.Module):
        default_act = nn.SiLU()

        def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
            super().__init__()
            self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        def forward(self, x):
            return self.act(self.bn(self.conv(x)))

    class C2f(nn.Module):
        def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
            super().__init__()
            self.c = int(c2 * e)
            self.cv1 = Conv(c1, 2 * self.c, 1, 1)
            self.cv2 = Conv((2 + n) * self.c, c2, 1)
            self.m = nn.ModuleList(nn.Identity() for _ in range(n))

        def forward(self, x):
            y = list(self.cv1(x).chunk(2, 1))
            y.extend(m(y[-1]) for m in self.m)
            return self.cv2(torch.cat(y, 1))

class Bottleneck_GBC(nn.Module):
    """深度可分离卷积 + 空间通道门控特征选择 Bottleneck"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.dw_conv = Conv(c_, c_, k[0], 1, g=c_)
        self.pw_conv = Conv(c_, c2, 1, 1)
        
        self.gating = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2, 1),
            nn.Sigmoid()
        )
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.pw_conv(self.dw_conv(self.cv1(x)))
        gate = self.gating(y)
        y = y * gate
        return x + y if self.add else y

class C3k2_GBC(C2f):
    """集成 GBC 门控深度可分离 Block 的 C3k2 模块"""
    def __init__(self, c1, c2=None, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        if isinstance(c2, bool):
            shortcut = c2
            c2 = c1
        if c2 is None:
            c2 = c1
        if isinstance(n, bool):
            shortcut = n
            n = 1
        shortcut = bool(shortcut)
        c1 = int(c1)
        c2 = int(c2)
        
        C2f.__init__(self, c1=c1, c2=c2, n=n, shortcut=shortcut, g=1, e=0.5)
        self.m = nn.ModuleList(
            Bottleneck_GBC(self.c, self.c, shortcut=shortcut, g=1, k=(3, 3), e=1.0)
            for _ in range(n)
        )
