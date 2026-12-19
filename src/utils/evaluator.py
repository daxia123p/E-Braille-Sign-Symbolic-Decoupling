#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
标准评估算子与 pycocotools 校验模块 (src/utils/evaluator.py)

功能:
1. evaluate_with_cocoeval: 使用官方 pycocotools.cocoeval 进行 AP50/AP75/mAP50-95 计算。
2. evaluate_detection_predictions: 标准 PR 曲线与 101 点插值 AP50 评测算子。
3. calculate_101point_ap: 修正的 101 点标准插值 AP 算法。
"""

import numpy as np

def evaluate_with_cocoeval(predictions, ground_truths, iou_thresh=None):
    """
    Compute official COCO detection metrics (AP50, AP75, mAP50-95) via pycocotools.
    If `iou_thresh` is provided, sets `coco_eval.params.iouThrs` accordingly.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        raise ImportError("pycocotools is required for evaluate_with_cocoeval; install via `pip install pycocotools>=2.0.7`.")

    max_x, max_y = 1024, 1024
    for gt_boxes in ground_truths.values():
        for b in gt_boxes:
            box = b["bbox"] if isinstance(b, dict) else b
            max_x = max(max_x, int(box[2]) + 16)
            max_y = max(max_y, int(box[3]) + 16)

    coco_gt_dict = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "braille_region"}]
    }

    img_name_to_id = {}
    ann_id_counter = 1
    for img_idx, (bname, gt_boxes) in enumerate(ground_truths.items(), start=1):
        img_name_to_id[bname] = img_idx
        coco_gt_dict["images"].append({"id": img_idx, "file_name": bname, "width": max_x, "height": max_y})
        for b in gt_boxes:
            box = b["bbox"] if isinstance(b, dict) else b
            w = max(0.0, box[2] - box[0])
            h = max(0.0, box[3] - box[1])
            coco_gt_dict["annotations"].append({
                "id": ann_id_counter,
                "image_id": img_idx,
                "category_id": 0,
                "bbox": [box[0], box[1], w, h],
                "area": w * h,
                "iscrowd": 0
            })
            ann_id_counter += 1

    coco_dt_list = []
    for p in predictions:
        bname = p["image_id"]
        if bname in img_name_to_id:
            box = p["bbox"]
            w = max(0.0, box[2] - box[0])
            h = max(0.0, box[3] - box[1])
            coco_dt_list.append({
                "image_id": img_name_to_id[bname],
                "category_id": 0,
                "bbox": [box[0], box[1], w, h],
                "score": float(p.get("score", 1.0))
            })

    coco_gt = COCO()
    coco_gt.dataset = coco_gt_dict
    coco_gt.createIndex()

    if len(coco_dt_list) == 0:
        return {"ap50": 0.0, "ap75": 0.0, "map50_95": 0.0}

    coco_dt = coco_gt.loadRes(coco_dt_list)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    if iou_thresh is not None:
        coco_eval.params.iouThrs = np.array([float(iou_thresh)])
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    if iou_thresh is not None:
        return {"ap_custom": float(coco_eval.stats[0])}
    return {
        "ap50": float(coco_eval.stats[1]),
        "ap75": float(coco_eval.stats[2]),
        "map50_95": float(coco_eval.stats[0])
    }

def compute_bbox_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    b1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    b2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = b1_area + b2_area - inter_area
    return inter_area / union if union > 0 else 0.0

def calculate_101point_ap(recalls, precisions):
    """修正的 101 点标准插值 AP 算法"""
    if len(recalls) == 0 or len(precisions) == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    p_interps = []

    for r_th in recall_thresholds:
        valid_indices = np.where(mrec[1:] >= r_th)[0]
        if len(valid_indices) > 0:
            p_interps.append(np.max(mpre[1:][valid_indices]))
        else:
            p_interps.append(0.0)

    return float(np.mean(p_interps))

def evaluate_detection_predictions(predictions, ground_truths, iou_threshold=0.5):
    """
    单源 PR 曲线计算与 101 点插值 AP50 评测算子
    """
    total_gts = sum(len(boxes) for boxes in ground_truths.values())
    if total_gts == 0:
        return {
            "ap50": 0.0,
            "recalls": np.array([0.0]),
            "precisions": np.array([0.0]),
            "total_tp": 0,
            "total_fp": len(predictions),
            "total_gt": 0
        }

    sorted_preds = sorted(predictions, key=lambda x: x.get("score", 1.0), reverse=True)
    matched_gt = {img: set() for img in ground_truths}

    tp = np.zeros(len(sorted_preds))
    fp = np.zeros(len(sorted_preds))

    for i, p in enumerate(sorted_preds):
        img_id = p["image_id"]
        p_box = p["bbox"]
        gts = ground_truths.get(img_id, [])
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, g_entry in enumerate(gts):
            if g_idx in matched_gt[img_id]:
                continue
            g_box = g_entry["bbox"] if isinstance(g_entry, dict) else g_entry
            iou = compute_bbox_iou(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp[i] = 1.0
            matched_gt[img_id].add(best_gt_idx)
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gts)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, np.finfo(np.float64).eps)
    ap50 = calculate_101point_ap(recalls, precisions)

    return {
        "ap50": float(ap50),
        "recalls": recalls,
        "precisions": precisions,
        "total_tp": int(cum_tp[-1]) if len(cum_tp) > 0 else 0,
        "total_fp": int(cum_fp[-1]) if len(cum_fp) > 0 else 0,
        "total_gt": total_gts
    }
