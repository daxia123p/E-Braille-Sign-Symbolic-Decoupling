#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B Q2 Step 5: Zero-Leakage Validation-Selected E2E Padding Sweep + Multi-Seed Detection & Spotting
========================================================================================================

Run with a Python environment containing torch, ultralytics>=8.4.0, and pycocotools>=2.0.7.

Part A: 46-Image (102-Crop) Strictly Out-of-Fold (OOF) E2E Validation Suite
  - Maps each of the 46 val images to an unseen CV fold k (0 training overlap asserted)
  - Aligns all 102 val crops to tight YOLO boxes (IoU > 0.85 asserted)
  - Selects validation-optimal padding r* (maximizing 3-seed mean val Beam F1) per recognizer family

Part B: Multi-Seed Front-End Detection Audit on the 70 Disjoint Held-Out Test Images
  - Asserts 0 overlap with all 448 CV images (fold0..4)
  - Evaluates Fold-0 3 Seeds (mean +/- SD) and All 15 Checkpoints (5 folds x 3 seeds, mean +/- SD)

Part C: Unbiased 70-Image Test E2E Spotting Evaluation
  - Paired 3-seed E2E (det_seed == rec_seed) for all 5 recognizer families x 6 paddings
  - Full 3 x 3 = 9 (det_seed x rec_seed) grid for primary Route B models
  - Both ICDAR Ignore-Region Protocol (99 canonical + 14 ignore) and Strict-All-113-Box Lower-Bound
  - Explicit unbiased single-point Test E2E metrics evaluated at validation-selected r*
  - Full-image GPU E2E latency (ms/img) for each architecture
"""

import os
import sys
import json
import time
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from dataset.braille_cell_dataset import make_transform, resolve_ctc_split_file
from utils.ueb_translator import braille_cells_to_english
from utils.evaluator import evaluate_with_cocoeval
from run_route_b_pilot import (
    levenshtein,
    ctc_greedy_decode_batch,
    ctc_prefix_beam_search_single,
    build_train_lexicon,
    get_idx2tok,
)
from run_route_b_q2_suite import (
    ALL_Q2_ARMS,
    PHASE2_REUSED_ARMS,
    SEEDS,
    build_q2_model,
)
from evaluate_e2e_route_b import PADDING_SETTINGS, compute_iou, expand_box

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


RECOGNIZER_FAMILIES = [
    ("legacy_eng62_matched_crnn", "stretch_eng62_matched_crnn"),
    ("route_b_cell65_matched_crnn", "aspectpad_cell65_matched_crnn"),
    ("route_b_cell65_ebraillenet", "aspectpad_cell65_ebraillenet"),
    ("route_b_cell65_svtr_tiny", "aspectpad_cell65_svtr_tiny"),
    ("route_b_cell65_vitstr_tiny", "aspectpad_cell65_vitstr_tiny"),
]

PRIMARY_GRID_FAMILIES = {
    "route_b_cell65_matched_crnn",
    "route_b_cell65_ebraillenet",
    "route_b_cell65_svtr_tiny",
}


def resolve_rec_ckpt(arm_name: str, seed: int) -> str:
    if arm_name in PHASE2_REUSED_ARMS:
        return os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed{seed}", "best_real.pt")
    return os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", f"{arm_name}_seed{seed}", "best_real.pt")


def img_stem_from_path(p: str) -> str:
    b = os.path.splitext(os.path.basename(p))[0]
    return b.split("_region")[0] if "_region" in b else b


def load_anno_by_img():
    eb_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign")
    anno_by_img = {}
    for s in ("train", "val", "test"):
        p = os.path.join(eb_dir, "annotations", f"{s}.corrected.json")
        with open(p, "r", encoding="utf-8") as f:
            for e in json.load(f):
                anno_by_img[os.path.basename(e["image"])] = e.get("instances", [])
    return anno_by_img


def load_yolo_boxes(lbl_p: str, w: int, h: int):
    yolo_boxes = []
    with open(lbl_p, "r", encoding="utf-8") as f:
        for line in f:
            ps = line.strip().split()
            if len(ps) >= 5 and int(ps[0]) == 0:
                cx, cy, bw, bh = [float(v) for v in ps[1:5]]
                yolo_boxes.append([
                    max(0.0, (cx - bw / 2.0) * w),
                    max(0.0, (cy - bh / 2.0) * h),
                    min(float(w), (cx + bw / 2.0) * w),
                    min(float(h), (cy + bh / 2.0) * h),
                ])
    return yolo_boxes


def load_oof_val_suite():
    eb_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign")
    val_txt = resolve_ctc_split_file(ROOT_DIR, "val")
    anno_by_img = load_anno_by_img()

    fold_outer = {}
    fold_train_sets = {}
    for k in range(5):
        with open(os.path.join(ROOT_DIR, "splits", f"fold{k}_outer_val.txt"), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    fold_outer[img_stem_from_path(line.strip())] = k
        tr = set()
        for part in ("inner_train", "inner_val"):
            with open(os.path.join(ROOT_DIR, "splits", f"fold{k}_{part}.txt"), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        tr.add(img_stem_from_path(line.strip()))
        fold_train_sets[k] = tr

    canon_by_img = {}
    with open(val_txt, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ps = line.rstrip("\r\n").split("\t")
            cp = os.path.basename(ps[0])
            canon_by_img.setdefault(cp.split("_")[0], {})[cp] = ps[1].strip()

    assert len(canon_by_img) == 46, f"Expected 46 val raw images, got {len(canon_by_img)}"

    suite = []
    total_canon = 0
    total_ignore = 0
    for stem in sorted(canon_by_img.keys()):
        k = fold_outer.get(stem, 0)
        assert stem not in fold_train_sets[k], f"Val image {stem} leaks into fold{k} training!"

        bname = f"{stem}.jpg"
        img_p = next((os.path.join(eb_dir, "images", sub, bname) for sub in ("val", "train", "test") if os.path.exists(os.path.join(eb_dir, "images", sub, bname))), None)
        lbl_p = next((os.path.join(eb_dir, "labels", sub, f"{stem}.txt") for sub in ("val", "train", "test") if os.path.exists(os.path.join(eb_dir, "labels", sub, f"{stem}.txt"))), None)
        assert img_p and lbl_p, f"Missing image/label for val {bname}"

        with Image.open(img_p) as im:
            w, h = im.size
        yolo_boxes = load_yolo_boxes(lbl_p, w, h)
        cp2jb = {os.path.basename(i["crop_path"]): i["bbox"] for i in anno_by_img[bname] if i.get("crop_path")}

        used_y = set()
        canon_gts = []
        for cp_name, eng_gt in canon_by_img[stem].items():
            # Crop annotations include an 8 px border around the tight YOLO detection box
            jb = cp2jb[cp_name]
            shrunk = [jb[0] + 8.0, jb[1] + 8.0, jb[2] - 8.0, jb[3] - 8.0]
            best_i, best_v = -1, -1.0
            for yi, yb in enumerate(yolo_boxes):
                if yi in used_y:
                    continue
                v = compute_iou(shrunk, yb)
                if v > best_v:
                    best_v, best_i = v, yi
            assert best_i != -1 and best_v > 0.85, f"Val alignment failed for {cp_name}: {best_v:.4f}"
            used_y.add(best_i)
            canon_gts.append({"bbox": yolo_boxes[best_i], "text": eng_gt, "crop_name": cp_name})
            total_canon += 1

        ignore_gts = [yolo_boxes[yi] for yi in range(len(yolo_boxes)) if yi not in used_y]
        total_ignore += len(ignore_gts)
        suite.append({
            "stem": stem,
            "bname": bname,
            "img_path": img_p,
            "width": w,
            "height": h,
            "oof_fold": k,
            "all_yolo_boxes": yolo_boxes,
            "canon_gts": canon_gts,
            "ignore_gts": ignore_gts,
        })

    assert total_canon == 102, f"Expected 102 canonical val crops, got {total_canon}"
    print(f"[VAL OOF SUITE] 46 images | {total_canon} canonical crops | {total_ignore} non-canonical boxes | 0 CV train overlap")
    return suite


def load_disjoint_test_suite_rigorous():
    eb_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign")
    test_txt = resolve_ctc_split_file(ROOT_DIR, "test")
    anno_by_img = load_anno_by_img()

    canon_by_img = {}
    with open(test_txt, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ps = line.rstrip("\r\n").split("\t")
            cp = os.path.basename(ps[0])
            canon_by_img.setdefault(cp.split("_")[0], {})[cp] = ps[1].strip()

    test_stems = set(canon_by_img.keys())
    assert len(test_stems) == 70
    # Assert ZERO overlap with ALL 5 CV folds (all 448 images)
    for k in range(5):
        for part in ("inner_train", "inner_val", "outer_val"):
            p = os.path.join(ROOT_DIR, "splits", f"fold{k}_{part}.txt")
            with open(p, "r", encoding="utf-8") as f:
                stems_k = {img_stem_from_path(l.strip()) for l in f if l.strip()}
            assert len(test_stems & stems_k) == 0, f"Test overlap with fold{k}_{part}!"

    suite = []
    total_canon, total_ignore = 0, 0
    for stem in sorted(canon_by_img.keys()):
        bname = f"{stem}.jpg"
        img_p = next((os.path.join(eb_dir, "images", sub, bname) for sub in ("test", "val", "train") if os.path.exists(os.path.join(eb_dir, "images", sub, bname))), None)
        lbl_p = next((os.path.join(eb_dir, "labels", sub, f"{stem}.txt") for sub in ("test", "val", "train") if os.path.exists(os.path.join(eb_dir, "labels", sub, f"{stem}.txt"))), None)
        assert img_p and lbl_p

        with Image.open(img_p) as im:
            w, h = im.size
        yolo_boxes = load_yolo_boxes(lbl_p, w, h)
        cp2jb = {os.path.basename(i["crop_path"]): i["bbox"] for i in anno_by_img[bname] if i.get("crop_path")}

        used_y = set()
        canon_gts = []
        for cp_name, eng_gt in canon_by_img[stem].items():
            # Crop annotations include an 8 px border around the tight YOLO detection box
            jb = cp2jb[cp_name]
            shrunk = [jb[0] + 8.0, jb[1] + 8.0, jb[2] - 8.0, jb[3] - 8.0]
            best_i, best_v = -1, -1.0
            for yi, yb in enumerate(yolo_boxes):
                if yi in used_y:
                    continue
                v = compute_iou(shrunk, yb)
                if v > best_v:
                    best_v, best_i = v, yi
            assert best_i != -1 and best_v > 0.85
            used_y.add(best_i)
            canon_gts.append({"bbox": yolo_boxes[best_i], "text": eng_gt, "crop_name": cp_name})
            total_canon += 1

        ignore_gts = [yolo_boxes[yi] for yi in range(len(yolo_boxes)) if yi not in used_y]
        total_ignore += len(ignore_gts)
        suite.append({
            "stem": stem,
            "bname": bname,
            "img_path": img_p,
            "width": w,
            "height": h,
            "all_yolo_boxes": yolo_boxes,
            "canon_gts": canon_gts,
            "ignore_gts": ignore_gts,
        })

    assert total_canon == 99 and total_ignore == 14
    print(f"[TEST SUITE] 70 disjoint images | {total_canon} canonical | {total_ignore} non-canonical | 0 overlap across ALL 448 CV images")
    return suite


def eval_detector_checkpoint(det_ckpt: str, suite: list):
    model = YOLO(det_ckpt)
    dense_preds = []
    coco_gts = {}
    op_preds_by_img = {}
    tp, fp, fn = 0, 0, 0

    for item in suite:
        res = model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)[0]
        boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            order = np.argsort(-confs)
            for idx in order:
                boxes.append((xyxy[idx].tolist(), float(confs[idx])))
        op_preds_by_img[item["bname"]] = boxes

        gts = item["all_yolo_boxes"]
        coco_gts[item["bname"]] = gts
        matched = set()
        for p_box, _ in boxes:
            best_i, best_idx = 0.0, -1
            for gi, gb in enumerate(gts):
                if gi in matched:
                    continue
                v = compute_iou(p_box, gb)
                if v > best_i:
                    best_i, best_idx = v, gi
            if best_i >= 0.5 and best_idx != -1:
                tp += 1
                matched.add(best_idx)
            else:
                fp += 1
        fn += len(gts) - len(matched)

        res_d = model.predict(source=item["img_path"], conf=0.001, iou=0.7, verbose=False)[0]
        if res_d.boxes is not None and len(res_d.boxes) > 0:
            xyxy = res_d.boxes.xyxy.cpu().numpy()
            confs = res_d.boxes.conf.cpu().numpy()
            for bi in range(len(confs)):
                dense_preds.append({"image_id": item["bname"], "category_id": 0, "score": float(confs[bi]), "bbox": xyxy[bi].tolist()})

    coco_ev = evaluate_with_cocoeval(dense_preds, coco_gts)
    prec = tp / max(tp + fp, 1) * 100.0
    rec = tp / max(tp + fn, 1) * 100.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    metrics = {
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1": round(f1, 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "coco_ap50": round(coco_ev["ap50"] * 100.0, 2),
        "coco_ap75": round(coco_ev["ap75"] * 100.0, 2),
        "coco_map50_95": round(coco_ev["map50_95"] * 100.0, 2),
    }
    return metrics, op_preds_by_img


def evaluate_e2e_image_both(canon_gts, ignore_gts, preds_sorted):
    """
    Computes BOTH:
      - ICDAR ignore-region counts (non-canonical boxes ignored if matched, else FP)
      - Strict-All-113-Box lower-bound counts (unmatched to 99 canonical -> FP unconditionally)
    """
    matched_canon = set()
    matched_crop_eval = set()
    tp = 0
    fp_icdar = 0
    fp_strict = 0
    matched_word_ok = 0
    matched_edits = 0
    matched_gt_chars = 0

    for p_box, _, p_text in preds_sorted:
        best_ci, best_c_iou = -1, 0.0
        for ci, g in enumerate(canon_gts):
            if ci in matched_canon:
                continue
            val = compute_iou(p_box, g["bbox"])
            if val > best_c_iou:
                best_c_iou, best_ci = val, ci

        if best_c_iou >= 0.5 and best_ci != -1:
            gt_txt = canon_gts[best_ci]["text"]
            if best_ci not in matched_crop_eval:
                matched_crop_eval.add(best_ci)
                matched_edits += levenshtein(p_text.lower(), gt_txt.lower())
                matched_gt_chars += len(gt_txt)
                if p_text.lower() == gt_txt.lower():
                    matched_word_ok += 1

            if p_text.lower() == gt_txt.lower():
                tp += 1
                matched_canon.add(best_ci)
            else:
                fp_icdar += 1
                fp_strict += 1
        else:
            fp_strict += 1
            is_ign = any(compute_iou(p_box, ib) >= 0.5 for ib in ignore_gts)
            if not is_ign:
                fp_icdar += 1

    fn = len(canon_gts) - len(matched_canon)
    return tp, fp_icdar, fp_strict, fn, matched_word_ok, len(matched_crop_eval), matched_edits, matched_gt_chars


def decode_detector_boxes(det_preds_by_img, suite, model, tf, idx2tok, target_mode, train_lexicon, device, pad_cfg):
    _, pad_type, pad_val = pad_cfg
    stats_g = [0, 0, 0, 0, 0, 0, 0, 0]
    stats_b = [0, 0, 0, 0, 0, 0, 0, 0]

    with torch.no_grad():
        for item in suite:
            bname = item["bname"]
            boxes = det_preds_by_img[bname]
            preds_g, preds_b = [], []
            if boxes:
                with Image.open(item["img_path"]) as im:
                    img_rgb = im.convert("RGB")
                w, h = img_rgb.size
                for p_box, score in boxes:
                    eb = expand_box(p_box, w, h, pad_type, pad_val)
                    if eb[2] <= eb[0] or eb[3] <= eb[1]:
                        continue
                    inp_t = tf(img_rgb.crop(tuple(eb))).unsqueeze(0).to(device)
                    logits = model(inp_t).float()
                    raw_g = ctc_greedy_decode_batch(logits, idx2tok)[0]
                    eng_g = braille_cells_to_english(raw_g) if target_mode == "braille_cell_65" else raw_g
                    eng_b, _ = ctc_prefix_beam_search_single(logits, idx2tok, target_mode, lexicon=train_lexicon, beam_width=40, lm_weight=2.0, length_penalty=0.2)
                    preds_g.append((p_box, score, eng_g))
                    preds_b.append((p_box, score, eng_b))

            rg = evaluate_e2e_image_both(item["canon_gts"], item["ignore_gts"], preds_g)
            rb = evaluate_e2e_image_both(item["canon_gts"], item["ignore_gts"], preds_b)
            for idx_k in range(8):
                stats_g[idx_k] += rg[idx_k]
                stats_b[idx_k] += rb[idx_k]

    def _pack(st):
        tp, fp_i, fp_s, fn, mok, mcnt, med, mch = st
        p_i = tp / max(tp + fp_i, 1) * 100.0
        r_i = tp / max(tp + fn, 1) * 100.0
        f1_i = (2 * p_i * r_i / (p_i + r_i)) if (p_i + r_i) > 0 else 0.0
        p_s = tp / max(tp + fp_s, 1) * 100.0
        f1_s = (2 * p_s * r_i / (p_s + r_i)) if (p_s + r_i) > 0 else 0.0
        return {
            "tp": tp,
            "fp_icdar": fp_i,
            "fp_strict": fp_s,
            "fn": fn,
            "precision": round(p_i, 2),
            "recall": round(r_i, 2),
            "f1": round(f1_i, 2),
            "strict_precision": round(p_s, 2),
            "strict_f1": round(f1_s, 2),
            "matched_word_acc": round(mok / max(mcnt, 1) * 100.0, 2),
            "matched_cer": round(med / max(mch, 1), 4),
        }

    return {"greedy": _pack(stats_g), "beam_train_lex": _pack(stats_b)}


def mean_std(vals):
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "values": [round(float(x), 4) for x in arr],
    }


def summarize_e2e_list(arr):
    out = {}
    for dec in ("greedy", "beam_train_lex"):
        out[dec] = {
            "f1_mean": round(float(np.mean([x[dec]["f1"] for x in arr])), 2),
            "f1_std": round(float(np.std([x[dec]["f1"] for x in arr], ddof=1)) if len(arr) > 1 else 0.0, 2),
            "precision_mean": round(float(np.mean([x[dec]["precision"] for x in arr])), 2),
            "precision_std": round(float(np.std([x[dec]["precision"] for x in arr], ddof=1)) if len(arr) > 1 else 0.0, 2),
            "recall_mean": round(float(np.mean([x[dec]["recall"] for x in arr])), 2),
            "recall_std": round(float(np.std([x[dec]["recall"] for x in arr], ddof=1)) if len(arr) > 1 else 0.0, 2),
            "strict_f1_mean": round(float(np.mean([x[dec]["strict_f1"] for x in arr])), 2),
            "strict_f1_std": round(float(np.std([x[dec]["strict_f1"] for x in arr], ddof=1)) if len(arr) > 1 else 0.0, 2),
            "matched_word_acc_mean": round(float(np.mean([x[dec]["matched_word_acc"] for x in arr])), 2),
            "matched_word_acc_std": round(float(np.std([x[dec]["matched_word_acc"] for x in arr], ddof=1)) if len(arr) > 1 else 0.0, 2),
            "matched_cer_mean": round(float(np.mean([x[dec]["matched_cer"] for x in arr])), 4),
        }
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    val_suite = load_oof_val_suite()
    test_suite = load_disjoint_test_suite_rigorous()
    train_lexicon = build_train_lexicon()

    # ------------------------------------------------------------------
    # Part B: Multi-Seed Front-End Detection Audit on 70 Test Images
    # ------------------------------------------------------------------
    all_15_det = {}
    fold0_preds_by_seed = {}
    for k in range(5):
        for s in SEEDS:
            ckpt_p = os.path.join(ROOT_DIR, "runs", "v8_nested", f"fold{k}_seed{s}", "detector_baseline", "weights", "best.pt")
            assert os.path.exists(ckpt_p), f"Missing detector checkpoint: {ckpt_p}"
            m, preds = eval_detector_checkpoint(ckpt_p, test_suite)
            all_15_det[f"fold{k}_seed{s}"] = m
            if k == 0:
                fold0_preds_by_seed[s] = preds

    det_fold0_summary = {
        metric: mean_std([all_15_det[f"fold0_seed{s}"][metric] for s in SEEDS])
        for metric in ("precision", "recall", "f1", "coco_ap50", "coco_ap75", "coco_map50_95")
    }
    det_all15_summary = {
        metric: mean_std([v[metric] for v in all_15_det.values()])
        for metric in ("precision", "recall", "f1", "coco_ap50", "coco_ap75", "coco_map50_95")
    }
    print(f"[DET TEST 70] Fold-0 (3 seeds): P={det_fold0_summary['precision']['mean']:.2f}±{det_fold0_summary['precision']['std']:.2f}%, R={det_fold0_summary['recall']['mean']:.2f}±{det_fold0_summary['recall']['std']:.2f}%, F1={det_fold0_summary['f1']['mean']:.2f}±{det_fold0_summary['f1']['std']:.2f}%, AP50={det_fold0_summary['coco_ap50']['mean']:.2f}±{det_fold0_summary['coco_ap50']['std']:.2f}%")
    print(f"[DET TEST 70] All-15 (5x3):     P={det_all15_summary['precision']['mean']:.2f}±{det_all15_summary['precision']['std']:.2f}%, R={det_all15_summary['recall']['mean']:.2f}±{det_all15_summary['recall']['std']:.2f}%, F1={det_all15_summary['f1']['mean']:.2f}±{det_all15_summary['f1']['std']:.2f}%, AP50={det_all15_summary['coco_ap50']['mean']:.2f}±{det_all15_summary['coco_ap50']['std']:.2f}%")

    # ------------------------------------------------------------------
    # Part A Prep: Cache OOF predictions on the 46 Val Images per det seed
    # ------------------------------------------------------------------
    val_oof_preds_by_seed = {s: {} for s in SEEDS}
    for s in SEEDS:
        for k in range(5):
            sub_items = [it for it in val_suite if it["oof_fold"] == k]
            if not sub_items:
                continue
            ckpt_p = os.path.join(ROOT_DIR, "runs", "v8_nested", f"fold{k}_seed{s}", "detector_baseline", "weights", "best.pt")
            model_det = YOLO(ckpt_p)
            for it in sub_items:
                res = model_det.predict(source=it["img_path"], conf=0.25, iou=0.45, verbose=False)[0]
                boxes = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    order = np.argsort(-confs)
                    for idx in order:
                        boxes.append((xyxy[idx].tolist(), float(confs[idx])))
                val_oof_preds_by_seed[s][it["bname"]] = boxes

    # ------------------------------------------------------------------
    # Evaluate Val OOF Padding Sweep & Test 70 Paired + 3x3 Grid E2E
    # ------------------------------------------------------------------
    val_sweep = {}
    val_optimal_padding = {}
    test_paired_sweep = {}
    test_grid3x3_sweep = {}
    test_unbiased_at_val_r = {}

    for rec_label, arm_name in RECOGNIZER_FAMILIES:
        cfg = ALL_Q2_ARMS[arm_name]
        gm, tm, arch = cfg["geom_mode"], cfg["target_mode"], cfg["arch"]
        tf = make_transform(gm, is_train=False)
        idx2tok, num_classes = get_idx2tok(tm)

        rec_models = {}
        for s_rec in SEEDS:
            ckpt_p = resolve_rec_ckpt(arm_name, s_rec)
            assert os.path.exists(ckpt_p), f"Missing rec ckpt: {ckpt_p}"
            m = build_q2_model(arch, num_classes).to(device)
            m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False)["model_state_dict"], strict=True)
            m.eval()
            rec_models[s_rec] = m

        # Val OOF sweep (paired s_det == s_rec)
        val_sweep[rec_label] = {}
        best_val_pad, best_val_f1 = None, -1.0
        for pad_cfg in PADDING_SETTINGS:
            pad_name = pad_cfg[0]
            arr = []
            for s in SEEDS:
                res = decode_detector_boxes(val_oof_preds_by_seed[s], val_suite, rec_models[s], tf, idx2tok, tm, train_lexicon, device, pad_cfg)
                res["seed"] = s
                arr.append(res)
            agg = summarize_e2e_list(arr)
            agg["per_seed"] = arr
            val_sweep[rec_label][pad_name] = agg
            if agg["beam_train_lex"]["f1_mean"] > best_val_f1:
                best_val_f1 = agg["beam_train_lex"]["f1_mean"]
                best_val_pad = pad_name

        val_optimal_padding[rec_label] = {"best_pad_on_val_oof": best_val_pad, "val_oof_beam_f1": round(best_val_f1, 2)}
        print(f"[VAL OOF OPTIMAL PAD] {rec_label}: r*={best_val_pad} (Val Beam F1={best_val_f1:.2f}%)")

        # Test 70 Paired + optional 3x3 Grid
        test_paired_sweep[rec_label] = {}
        if rec_label in PRIMARY_GRID_FAMILIES:
            test_grid3x3_sweep[rec_label] = {}

        for pad_cfg in PADDING_SETTINGS:
            pad_name = pad_cfg[0]
            paired_arr = []
            for s in SEEDS:
                res = decode_detector_boxes(fold0_preds_by_seed[s], test_suite, rec_models[s], tf, idx2tok, tm, train_lexicon, device, pad_cfg)
                res["det_seed"] = s
                res["rec_seed"] = s
                paired_arr.append(res)
            agg_p = summarize_e2e_list(paired_arr)
            agg_p["per_seed"] = paired_arr
            test_paired_sweep[rec_label][pad_name] = agg_p

            if rec_label in PRIMARY_GRID_FAMILIES:
                grid_arr = []
                for s_det in SEEDS:
                    for s_rec in SEEDS:
                        if s_det == s_rec:
                            res = dict(next(x for x in paired_arr if x["det_seed"] == s_det))
                        else:
                            res = decode_detector_boxes(fold0_preds_by_seed[s_det], test_suite, rec_models[s_rec], tf, idx2tok, tm, train_lexicon, device, pad_cfg)
                            res["det_seed"] = s_det
                            res["rec_seed"] = s_rec
                        grid_arr.append(res)
                agg_g = summarize_e2e_list(grid_arr)
                agg_g["per_pair"] = grid_arr
                test_grid3x3_sweep[rec_label][pad_name] = agg_g

        test_unbiased_at_val_r[rec_label] = {
            "val_selected_pad": best_val_pad,
            "paired_3seed": test_paired_sweep[rec_label][best_val_pad],
            "grid_3x3": test_grid3x3_sweep[rec_label][best_val_pad] if rec_label in PRIMARY_GRID_FAMILIES else None,
        }

    # ------------------------------------------------------------------
    # Full-Image E2E Latency across Architectures (Fold0 Seed123 Det + Seed42 Rec at val r*)
    # ------------------------------------------------------------------
    det_lat_model = YOLO(os.path.join(ROOT_DIR, "runs", "v8_nested", "fold0_seed123", "detector_baseline", "weights", "best.pt"))
    for item in test_suite[:5]:
        _ = det_lat_model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()

    e2e_latency = {}
    for rec_label, arm_name in RECOGNIZER_FAMILIES:
        if rec_label == "legacy_eng62_matched_crnn":
            continue
        cfg = ALL_Q2_ARMS[arm_name]
        gm, tm, arch = cfg["geom_mode"], cfg["target_mode"], cfg["arch"]
        tf = make_transform(gm, is_train=False)
        idx2tok, num_classes = get_idx2tok(tm)
        m_rec = build_q2_model(arch, num_classes).to(device)
        m_rec.load_state_dict(torch.load(resolve_rec_ckpt(arm_name, 42), map_location=device, weights_only=False)["model_state_dict"], strict=True)
        m_rec.eval()
        r_name = val_optimal_padding[rec_label]["best_pad_on_val_oof"]
        pad_cfg = next(x for x in PADDING_SETTINGS if x[0] == r_name)

        lat_dict = {"pad_used": r_name}
        for dec_mode in ("greedy", "beam_train_lex"):
            runs_ms = []
            for _ in range(3):
                t0 = time.perf_counter()
                with torch.no_grad():
                    for item in test_suite:
                        res = det_lat_model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)[0]
                        if res.boxes is not None and len(res.boxes) > 0:
                            with Image.open(item["img_path"]) as im:
                                img_rgb = im.convert("RGB")
                            w, h = img_rgb.size
                            for b in res.boxes.xyxy.cpu().numpy().tolist():
                                eb = expand_box(b, w, h, pad_cfg[1], pad_cfg[2])
                                if eb[2] <= eb[0] or eb[3] <= eb[1]:
                                    continue
                                inp_t = tf(img_rgb.crop(tuple(eb))).unsqueeze(0).to(device)
                                logits = m_rec(inp_t).float()
                                if dec_mode == "greedy":
                                    raw_g = ctc_greedy_decode_batch(logits, idx2tok)[0]
                                    _ = braille_cells_to_english(raw_g) if tm == "braille_cell_65" else raw_g
                                else:
                                    _ = ctc_prefix_beam_search_single(logits, idx2tok, tm, lexicon=train_lexicon, beam_width=40, lm_weight=2.0, length_penalty=0.2)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                runs_ms.append((time.perf_counter() - t0) / len(test_suite) * 1000.0)
            lat_dict[dec_mode] = {
                "mean_ms_per_image": round(float(np.mean(runs_ms)), 2),
                "std_ms_per_image": round(float(np.std(runs_ms, ddof=1)), 2),
                "fps": round(1000.0 / float(np.mean(runs_ms)), 1),
            }
        e2e_latency[rec_label] = lat_dict

    out_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_e2e_rigorous.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "detector_test70": {
                    "fold0_3seeds": det_fold0_summary,
                    "all15_5folds_3seeds": det_all15_summary,
                    "per_checkpoint": all_15_det,
                },
                "val_oof_padding_selection": val_optimal_padding,
                "val_oof_padding_sweep": val_sweep,
                "test70_unbiased_at_val_r_star": test_unbiased_at_val_r,
                "test70_paired_3seed_sweep": test_paired_sweep,
                "test70_grid_3x3_sweep": test_grid3x3_sweep,
                "e2e_latency_on_70_images": e2e_latency,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 104)
    print("UNBIASED 70-IMAGE TEST E2E SPOTTING AT VALIDATION-SELECTED r* (PAIRED 3-SEED & 3x3 GRID)")
    print("=" * 104)
    for rec_label, _ in RECOGNIZER_FAMILIES:
        info = test_unbiased_at_val_r[rec_label]
        r_star = info["val_selected_pad"]
        pb = info["paired_3seed"]["beam_train_lex"]
        msg = (
            f"{rec_label:<28} | r*={r_star:<9} | "
            f"Paired Beam F1={pb['f1_mean']:5.2f}±{pb['f1_std']:4.2f}% "
            f"(Strict113={pb['strict_f1_mean']:5.2f}%, MatchedWAcc={pb['matched_word_acc_mean']:5.2f}%)"
        )
        if info["grid_3x3"]:
            gb = info["grid_3x3"]["beam_train_lex"]
            msg += f" | 3x3 Grid F1={gb['f1_mean']:5.2f}±{gb['f1_std']:4.2f}%"
        print(msg)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
