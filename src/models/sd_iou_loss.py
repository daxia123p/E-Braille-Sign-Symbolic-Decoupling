#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SDIoU (Scale & Direction IoU) 损失函数算子 (src/models/sd_iou_loss.py)

完整数学公式:
L_SDIoU = 1 - IoU_SD
IoU_SD = IoU - (rho^2 / c^2) - alpha * Delta_scale - beta * Delta_dir

其中:
- rho^2 / c^2: 中心点欧氏距离惩罚项 (继承自 CIoU/DIoU)
- Delta_scale: 尺度失真项, (1 - exp(-((w-w_gt)^2 / max(w,w_gt)^2))) + (1 - exp(-((h-h_gt)^2 / max(h,h_gt)^2))), alpha = 0.5
- Delta_dir: 中心连线方向角惩罚项, sin(2 * theta) = 2 * dx * dy / (dx^2 + dy^2 + eps), beta = 0.2
"""

import torch
import torch.nn as nn

def bbox_sd_iou(box1, box2, xywh=True, alpha=0.5, beta=0.2, eps=1e-7):
    """
    计算 SDIoU (Scale & Direction IoU)。
    box1, box2: (N, 4) 张量，格式为 xywh 或 xyxy。
    """
    if xywh:
        b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
        b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
        b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
        b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
        w1, h1 = box1[..., 2], box1[..., 3]
        w2, h2 = box2[..., 2], box2[..., 3]
        xc1, yc1 = box1[..., 0], box1[..., 1]
        xc2, yc2 = box2[..., 0], box2[..., 1]
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
        xc1, yc1 = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
        xc2, yc2 = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2

    # 1. 基础交并比 (IoU)
    inter_x1 = torch.max(b1_x1, b2_x1)
    inter_y1 = torch.max(b1_y1, b2_y1)
    inter_x2 = torch.min(b1_x2, b2_x2)
    inter_y2 = torch.min(b1_y2, b2_y2)
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area + eps
    iou = inter_area / union_area

    # 2. 最小包围盒对角线长度 c^2 与中心距离 rho^2 (Distance Penalty)
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = (xc1 - xc2) ** 2 + (yc1 - yc2) ** 2
    r_distance = rho2 / c2

    # 3. 尺度失真惩罚项 (Scale Penalty, alpha = 0.5)
    w_max = torch.max(w1, w2).clamp(min=eps)
    h_max = torch.max(h1, h2).clamp(min=eps)
    delta_scale = (1.0 - torch.exp(-((w1 - w2) / w_max) ** 2)) + (1.0 - torch.exp(-((h1 - h2) / h_max) ** 2))

    # 4. 中心连线方向角惩罚项 (Direction Penalty, beta = 0.2)
    dx = torch.abs(xc1 - xc2)
    dy = torch.abs(yc1 - yc2)
    dist2 = dx ** 2 + dy ** 2 + eps
    delta_dir = (2.0 * dx * dy) / dist2

    # 5. 组合 SDIoU
    sd_iou = iou - r_distance - alpha * delta_scale - beta * delta_dir
    return sd_iou

class SDIoULoss(nn.Module):
    """SDIoU Loss 封装类"""
    def __init__(self, alpha=0.5, beta=0.2, eps=1e-7):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, pred_boxes, target_boxes, xywh=True):
        sd_iou = bbox_sd_iou(pred_boxes, target_boxes, xywh=xywh, alpha=self.alpha, beta=self.beta, eps=self.eps)
        return 1.0 - sd_iou
