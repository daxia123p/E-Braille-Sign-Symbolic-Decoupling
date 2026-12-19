#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fixed Strictly Out-of-Fold (OOF) Bounding-Box Occlusion Audit (Table 6 Fix).

Fixes all 3 defects in evaluate_shortcut_resistance.py:
1. Consistent GT Coordinate System: loads GT boxes directly from
   data/E-Braille-Sign/labels/{train,val,test}/{stem}.txt in pixel xyxy,
   matching the exact YOLO coordinate system used for both training and masking
   (eliminating the 8px expanded corrected.json mismatch).
2. Strictly Out-of-Fold (OOF): evaluates fold{f}_outer_val.txt exclusively with
   runs/v8_nested/fold{f}_seed42/{detector_baseline,detector_ours}/weights/best.pt,
   asserting 0 overlap with inner_train and 448 total unique OOF images.
3. Evaluates 3 conditions:
   - full_image: unperturbed image
   - braille_zeroed: GT boxes filled with (0, 0, 0)
   - braille_bg_filled: GT boxes filled with local 3-px outer-ring median RGB
"""

import os
import sys
import json
import hashlib
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as ul_tasks

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from models.gbc import C3k2_GBC
from models.ulsam import ULSAM
from utils.evaluator import evaluate_with_cocoeval

ul_tasks.__dict__["C3k2_GBC"] = C3k2_GBC
ul_modules.__dict__["C3k2_GBC"] = C3k2_GBC
ul_tasks.__dict__["ULSAM"] = ULSAM
ul_modules.__dict__["ULSAM"] = ULSAM

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_yolo_label_path(img_name: str):
    stem = os.path.splitext(img_name)[0]
    for sub in ("train", "val", "test"):
        p = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "labels", sub, f"{stem}.txt")
        if os.path.exists(p):
            return p
    return None


def load_gt_boxes_pixel_xyxy(img_path: str, img_w: int, img_h: int):
    lbl_p = find_yolo_label_path(os.path.basename(img_path))
    boxes = []
    if lbl_p and os.path.exists(lbl_p):
        with open(lbl_p, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    if cls_id != 0:
                        continue
                    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
                    x1 = max(0, int(round((cx - bw / 2.0) * img_w)))
                    y1 = max(0, int(round((cy - bh / 2.0) * img_h)))
                    x2 = min(img_w, int(round((cx + bw / 2.0) * img_w)))
                    y2 = min(img_h, int(round((cy + bh / 2.0) * img_h)))
                    if x2 > x1 and y2 > y1:
                        boxes.append([x1, y1, x2, y2])
    return boxes


def apply_occlusion(orig_img: Image.Image, boxes, mode: str):
    if mode == "full_image":
        return orig_img, 0

    orig_np = np.asarray(orig_img)
    h, w = orig_np.shape[:2]
    masked_img = orig_img.copy()
    draw = ImageDraw.Draw(masked_img)

    for (x1, y1, x2, y2) in boxes:
        if mode == "braille_zeroed":
            draw.rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
        elif mode == "braille_bg_filled":
            rx1, ry1 = max(0, x1 - 3), max(0, y1 - 3)
            rx2, ry2 = min(w, x2 + 3), min(h, y2 + 3)
            patch = orig_np[ry1:ry2, rx1:rx2]
            ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
            ring_mask[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = False
            ring_pixels = patch[ring_mask]
            if len(ring_pixels) > 0:
                med = np.clip(np.round(np.median(ring_pixels, axis=0)), 0, 255).astype(np.uint8)
                fill_color = (int(med[0]), int(med[1]), int(med[2]))
            else:
                fill_color = (128, 128, 128)
            draw.rectangle([x1, y1, x2, y2], fill=fill_color)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    masked_np = np.asarray(masked_img)
    changed_pixels = int((orig_np != masked_np).any(axis=2).sum())
    return masked_img, changed_pixels


def evaluate_detector_family(det_family: str):
    assert det_family in ("detector_baseline", "detector_ours")
    print("\n" + "=" * 80)
    print(f"[OOF OCCLUSION AUDIT] Model Family: {det_family}")
    print("=" * 80)

    modes = ("full_image", "braille_zeroed", "braille_bg_filled")
    pooled_preds = {m: [] for m in modes}
    pooled_gts = {}
    per_fold_results = {}
    ckpt_hashes = {}
    pixel_stats = {
        "braille_zeroed": {"total_changed_pixels": 0, "modified_images": 0, "label_images": 0},
        "braille_bg_filled": {"total_changed_pixels": 0, "modified_images": 0, "label_images": 0},
    }
    seen_oof_images = set()

    for f_idx in range(5):
        inner_train_txt = os.path.join(ROOT_DIR, "splits", f"fold{f_idx}_inner_train.txt")
        outer_val_txt = os.path.join(ROOT_DIR, "splits", f"fold{f_idx}_outer_val.txt")
        with open(inner_train_txt, "r", encoding="utf-8") as f:
            tr_names = {os.path.basename(l.strip()) for l in f if l.strip()}
        with open(outer_val_txt, "r", encoding="utf-8") as f:
            val_rels = [l.strip() for l in f if l.strip()]
        val_names = {os.path.basename(p) for p in val_rels}

        overlap = tr_names & val_names
        assert len(overlap) == 0, f"Fold {f_idx} train/val overlap detected: {overlap}"
        seen_oof_images.update(val_names)

        ckpt_p = os.path.join(ROOT_DIR, "runs", "v8_nested", f"fold{f_idx}_seed42", det_family, "weights", "best.pt")
        assert os.path.exists(ckpt_p), f"Missing checkpoint: {ckpt_p}"
        ckpt_hashes[f"fold{f_idx}"] = compute_file_sha256(ckpt_p)
        model = YOLO(ckpt_p)

        fold_gts = {}
        fold_preds = {m: [] for m in modes}

        for rel_p in val_rels:
            abs_p = os.path.join(ROOT_DIR, rel_p)
            bname = os.path.basename(rel_p)
            with Image.open(abs_p) as im:
                orig_img = im.convert("RGB")
            img_w, img_h = orig_img.size
            gt_boxes = load_gt_boxes_pixel_xyxy(abs_p, img_w, img_h)
            fold_gts[bname] = gt_boxes
            pooled_gts[bname] = gt_boxes

            for mode in modes:
                inp_img, changed_px = apply_occlusion(orig_img, gt_boxes, mode)
                if mode in pixel_stats and len(gt_boxes) > 0:
                    pixel_stats[mode]["label_images"] += 1
                    pixel_stats[mode]["total_changed_pixels"] += changed_px
                    assert changed_px > 0, f"Zero changed pixels on {bname} under {mode}!"
                    pixel_stats[mode]["modified_images"] += 1

                res = model.predict(source=inp_img, conf=0.001, iou=0.7, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    for bi in range(len(confs)):
                        pred_item = {
                            "image_id": bname,
                            "category_id": 0,
                            "score": float(confs[bi]),
                            "bbox": xyxy[bi].tolist(),
                        }
                        fold_preds[mode].append(pred_item)
                        pooled_preds[mode].append(pred_item)

        per_fold_results[f"fold{f_idx}"] = {"num_images": len(val_rels), "num_gt_boxes": sum(len(v) for v in fold_gts.values())}
        for mode in modes:
            ev = evaluate_with_cocoeval(fold_preds[mode], fold_gts)
            per_fold_results[f"fold{f_idx}"][mode] = {
                "ap50": round(ev["ap50"] * 100.0, 4),
                "ap75": round(ev["ap75"] * 100.0, 4),
                "map50_95": round(ev["map50_95"] * 100.0, 4),
                "total_predictions": len(fold_preds[mode]),
            }

    assert len(seen_oof_images) == 448, f"Expected 448 unique OOF images, got {len(seen_oof_images)}"
    assert len(pooled_gts) == 448

    pooled_summary = {}
    for mode in modes:
        ev = evaluate_with_cocoeval(pooled_preds[mode], pooled_gts)
        pooled_summary[mode] = {
            "ap50": round(ev["ap50"] * 100.0, 4),
            "ap75": round(ev["ap75"] * 100.0, 4),
            "map50_95": round(ev["map50_95"] * 100.0, 4),
            "total_predictions": len(pooled_preds[mode]),
        }

    base_ap50 = pooled_summary["full_image"]["ap50"]
    for m in ("braille_zeroed", "braille_bg_filled"):
        drop_pct = ((base_ap50 - pooled_summary[m]["ap50"]) / base_ap50 * 100.0) if base_ap50 > 0 else 0.0
        pooled_summary[m]["relative_ap50_drop_pct"] = round(drop_pct, 4)

    print(f"\n  [POOLED 448 OOF] {det_family}:")
    for m in modes:
        r = pooled_summary[m]
        extra = f" | Drop={r['relative_ap50_drop_pct']:.2f}%" if "relative_ap50_drop_pct" in r else ""
        print(f"    - {m:<18s}: AP50={r['ap50']:6.2f}% | AP75={r['ap75']:6.2f}% | mAP50-95={r['map50_95']:6.2f}% | preds={r['total_predictions']}{extra}")

    return {
        "detector_family": det_family,
        "total_oof_images": len(pooled_gts),
        "total_gt_boxes": sum(len(v) for v in pooled_gts.values()),
        "checkpoint_sha256_by_fold": ckpt_hashes,
        "pixel_modification_audit": pixel_stats,
        "pooled_448_oof": pooled_summary,
        "per_fold": per_fold_results,
    }


def main():
    out_dir = os.path.join(ROOT_DIR, "runs", "route_b_phase2")
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "protocol": "Strictly Out-of-Fold 5-Fold Bounding-Box Occlusion Audit (labels/*.txt GT, conf=0.001, iou=0.7)",
        "results": {
            "detector_baseline": evaluate_detector_family("detector_baseline"),
            "detector_ours": evaluate_detector_family("detector_ours"),
        },
    }
    out_p = os.path.join(out_dir, "occlusion_oof_fixed.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] {out_p}")


if __name__ == "__main__":
    main()
