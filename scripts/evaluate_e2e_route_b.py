#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B — Phase 2: Real Disjoint End-to-End Cascaded Spotting + Padding Sweep.

Evaluates on the 70 strictly disjoint held-out test images (99 canonical crops
from data/E-Braille-Sign/ctc_labels/test.txt; 0 overlap with
fold0_inner_train and fold0_inner_val) using:
- Front-end detector: runs/v8_nested/fold0_seed123/detector_baseline/weights/best.pt
- Route B Recognizer: aspectpad_cell65_matched_crnn (seeds 42, 123, 456)
- Legacy Baseline Recognizer: stretch_eng62_matched_crnn (seeds 42, 123, 456)
- Padding sweep: [0.0, 0.05, 0.10, 0.15, 0.20] relative + fixed_8px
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

from dataset.braille_cell_dataset import make_transform, load_vocab62, resolve_ctc_split_file
from models.crnn import EBrailleNet, MatchedBaselineCRNN
from utils.ueb_translator import IDX2CELL, NUM_CELL_CLASSES, braille_cells_to_english
from utils.evaluator import evaluate_with_cocoeval
from run_route_b_pilot import (
    levenshtein,
    ctc_greedy_decode_batch,
    ctc_prefix_beam_search_single,
    build_train_lexicon,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEEDS = [42, 123, 456]
PADDING_SETTINGS = [
    ("rel_0pct", "rel", 0.00),
    ("rel_5pct", "rel", 0.05),
    ("rel_10pct", "rel", 0.10),
    ("rel_15pct", "rel", 0.15),
    ("rel_20pct", "rel", 0.20),
    ("fixed_8px", "px", 8.0),
]


def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def load_disjoint_test_suite():
    eb_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign")
    test_txt = resolve_ctc_split_file(ROOT_DIR, "test")

    canon_by_img = {}
    with open(test_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            cp_name = os.path.basename(parts[0])
            img_stem = cp_name.split("_")[0]
            canon_by_img.setdefault(img_stem, {})[cp_name] = parts[1].strip()

    # Assert 0 overlap with fold0_inner_train & fold0_inner_val
    with open(os.path.join(ROOT_DIR, "splits", "fold0_inner_train.txt"), "r", encoding="utf-8") as f:
        f0_tr = {os.path.basename(l.strip()) for l in f if l.strip()}
    with open(os.path.join(ROOT_DIR, "splits", "fold0_inner_val.txt"), "r", encoding="utf-8") as f:
        f0_va = {os.path.basename(l.strip()) for l in f if l.strip()}
    test_img_names = {f"{stem}.jpg" for stem in canon_by_img}
    assert len(test_img_names) == 70, f"Expected 70 unique test images, got {len(test_img_names)}"
    assert len(test_img_names & f0_tr) == 0, "Test images overlap with fold0_inner_train!"
    assert len(test_img_names & f0_va) == 0, "Test images overlap with fold0_inner_val!"

    anno_by_img = {}
    for s in ("train", "val", "test"):
        p = os.path.join(eb_dir, "annotations", f"{s}.corrected.json")
        with open(p, "r", encoding="utf-8") as f:
            for e in json.load(f):
                anno_by_img[os.path.basename(e["image"])] = e.get("instances", [])

    suite = []
    total_canon = 0
    total_ignore = 0

    for stem in sorted(canon_by_img.keys()):
        bname = f"{stem}.jpg"
        img_p = next(
            (os.path.join(eb_dir, "images", sub, bname) for sub in ("test", "val", "train") if os.path.exists(os.path.join(eb_dir, "images", sub, bname))),
            None,
        )
        lbl_p = next(
            (os.path.join(eb_dir, "labels", sub, f"{stem}.txt") for sub in ("test", "val", "train") if os.path.exists(os.path.join(eb_dir, "labels", sub, f"{stem}.txt"))),
            None,
        )
        assert img_p and lbl_p, f"Missing image or label for {bname}"

        with Image.open(img_p) as im:
            w, h = im.size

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

        insts = anno_by_img[bname]
        cp2jb = {os.path.basename(i["crop_path"]): i["bbox"] for i in insts if i.get("crop_path")}

        # Match each canonical crop to a unique tight YOLO box via 8px-shrunk alignment
        used_y_idx = set()
        canon_gts = []
        for cp_name, eng_gt in canon_by_img[stem].items():
            jb = cp2jb[cp_name]
            shrunk = [jb[0] + 8.0, jb[1] + 8.0, jb[2] - 8.0, jb[3] - 8.0]
            best_idx = -1
            best_iou = -1.0
            for yi, yb in enumerate(yolo_boxes):
                if yi in used_y_idx:
                    continue
                val = compute_iou(shrunk, yb)
                if val > best_iou:
                    best_iou = val
                    best_idx = yi
            assert best_idx != -1 and best_iou > 0.85, f"Alignment failed for {cp_name}: best_iou={best_iou:.4f}"
            used_y_idx.add(best_idx)
            canon_gts.append({"bbox": yolo_boxes[best_idx], "text": eng_gt, "crop_name": cp_name})
            total_canon += 1

        ignore_gts = [yolo_boxes[yi] for yi in range(len(yolo_boxes)) if yi not in used_y_idx]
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

    assert total_canon == 99, f"Expected 99 canonical GTs, got {total_canon}"
    print(f"[SUITE] Loaded {len(suite)} disjoint test images | {total_canon} canonical GT boxes | {total_ignore} non-canonical ignore boxes | 0 fold0 overlap")
    return suite


def expand_box(box, w, h, pad_type, pad_val):
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    if pad_type == "rel":
        dx = pad_val * bw
        dy = pad_val * bh
    else:
        dx = pad_val
        dy = pad_val
    nx1 = max(0, int(round(x1 - dx)))
    ny1 = max(0, int(round(y1 - dy)))
    nx2 = min(w, int(round(x2 + dx)))
    ny2 = min(h, int(round(y2 + dy)))
    return [nx1, ny1, nx2, ny2]


def evaluate_e2e_image(canon_gts, ignore_gts, preds_sorted):
    """
    preds_sorted: list of (bbox_tight, score, pred_text) sorted by score desc.
    Returns TP, FP, FN, matched_word_correct, matched_crop_count, matched_edits, matched_gt_chars.
    """
    matched_canon = set()
    matched_crop_eval = set()
    tp = 0
    fp = 0
    matched_word_ok = 0
    matched_edits = 0
    matched_gt_chars = 0

    for p_box, score, p_text in preds_sorted:
        best_ci = -1
        best_c_iou = 0.0
        for ci, g in enumerate(canon_gts):
            if ci in matched_canon:
                continue
            val = compute_iou(p_box, g["bbox"])
            if val > best_c_iou:
                best_c_iou = val
                best_ci = ci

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
                fp += 1
        else:
            # Check ignore regions (ICDAR protocol: don't penalize matches to non-canonical boxes)
            is_ign = any(compute_iou(p_box, ib) >= 0.5 for ib in ignore_gts)
            if not is_ign:
                fp += 1

    fn = len(canon_gts) - len(matched_canon)
    return tp, fp, fn, matched_word_ok, len(matched_crop_eval), matched_edits, matched_gt_chars


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    suite = load_disjoint_test_suite()
    train_lexicon = build_train_lexicon()
    _, idx2char62 = load_vocab62(ROOT_DIR)

    det_ckpt = os.path.join(ROOT_DIR, "runs", "v8_nested", "fold0_seed123", "detector_baseline", "weights", "best.pt")
    assert os.path.exists(det_ckpt), f"Missing detector checkpoint: {det_ckpt}"
    det_model = YOLO(det_ckpt)

    # 1. Measure front-end detection performance & latency on the 70 disjoint test images
    # Dense pass for COCO AP50 (conf=0.001) + operating pass (conf=0.25, iou=0.45)
    dense_preds = []
    coco_gts = {}
    op_preds_by_img = {}
    det_tp, det_fp, det_fn = 0, 0, 0

    # Warmup detector
    for item in suite[:5]:
        _ = det_model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)
    if device.type == "cuda":
        torch.cuda.synchronize()

    det_latencies = []
    for rep in range(3):
        t0 = time.perf_counter()
        for item in suite:
            res = det_model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)[0]
            if rep == 0:
                boxes = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    order = np.argsort(-confs)
                    for idx in order:
                        boxes.append((xyxy[idx].tolist(), float(confs[idx])))
                op_preds_by_img[item["bname"]] = boxes
        if device.type == "cuda":
            torch.cuda.synchronize()
        det_latencies.append((time.perf_counter() - t0) / len(suite) * 1000.0)

    # Evaluate detector at conf=0.25 against all 113 tight YOLO GT boxes
    for item in suite:
        gts = item["all_yolo_boxes"]
        coco_gts[item["bname"]] = gts
        matched = set()
        for p_box, score in op_preds_by_img[item["bname"]]:
            best_i, best_idx = 0.0, -1
            for gi, gb in enumerate(gts):
                if gi in matched:
                    continue
                v = compute_iou(p_box, gb)
                if v > best_i:
                    best_i = v
                    best_idx = gi
            if best_i >= 0.5 and best_idx != -1:
                det_tp += 1
                matched.add(best_idx)
            else:
                det_fp += 1
        det_fn += len(gts) - len(matched)

        res_dense = det_model.predict(source=item["img_path"], conf=0.001, iou=0.7, verbose=False)[0]
        if res_dense.boxes is not None and len(res_dense.boxes) > 0:
            xyxy = res_dense.boxes.xyxy.cpu().numpy()
            confs = res_dense.boxes.conf.cpu().numpy()
            for bi in range(len(confs)):
                dense_preds.append({
                    "image_id": item["bname"],
                    "category_id": 0,
                    "score": float(confs[bi]),
                    "bbox": xyxy[bi].tolist(),
                })

    coco_ev = evaluate_with_cocoeval(dense_preds, coco_gts)
    det_prec = det_tp / max(det_tp + det_fp, 1) * 100.0
    det_rec = det_tp / max(det_tp + det_fn, 1) * 100.0
    det_f1 = (2 * det_prec * det_rec / (det_prec + det_rec)) if (det_prec + det_rec) > 0 else 0.0
    det_summary = {
        "checkpoint": os.path.relpath(det_ckpt, ROOT_DIR),
        "num_images": len(suite),
        "total_yolo_gt_boxes": det_tp + det_fn,
        "operating_conf": 0.25,
        "operating_iou": 0.45,
        "tp": det_tp,
        "fp": det_fp,
        "fn": det_fn,
        "precision": round(det_prec, 2),
        "recall": round(det_rec, 2),
        "f1": round(det_f1, 2),
        "coco_ap50": round(coco_ev["ap50"] * 100.0, 2),
        "coco_map50_95": round(coco_ev["map50_95"] * 100.0, 2),
        "det_latency_ms_per_image_mean": round(float(np.mean(det_latencies)), 2),
        "det_latency_ms_per_image_std": round(float(np.std(det_latencies, ddof=1)), 2),
    }
    print(f"\n[DETECTOR ON 70 DISJOINT TEST IMAGES] P={det_prec:.2f}% | R={det_rec:.2f}% | F1={det_f1:.2f}% | COCO AP50={det_summary['coco_ap50']:.2f}% | Latency={det_summary['det_latency_ms_per_image_mean']:.2f} ms/img")

    # 2. Load 9 trained recognizers (3 arms x 3 seeds)
    rec_configs = [
        ("legacy_eng62_matched_crnn", "stretch_eng62_matched_crnn", MatchedBaselineCRNN, "stretch", "english_62", 62, idx2char62),
        ("route_b_cell65_matched_crnn", "aspectpad_cell65_matched_crnn", MatchedBaselineCRNN, "aspect_pad", "braille_cell_65", NUM_CELL_CLASSES, IDX2CELL),
        ("route_b_cell65_ebraillenet", "aspectpad_cell65_ebraillenet", EBrailleNet, "aspect_pad", "braille_cell_65", NUM_CELL_CLASSES, IDX2CELL),
    ]

    sweep_results = {}
    for rec_label, arm_name, model_cls, geom_mode, target_mode, num_cls, idx2tok in rec_configs:
        tf = make_transform(geom_mode, is_train=False)
        models = {}
        for seed in SEEDS:
            ckpt_p = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed{seed}", "best_real.pt")
            assert os.path.exists(ckpt_p), f"Missing recognizer checkpoint: {ckpt_p}"
            m = model_cls(num_classes=num_cls, hidden_size=256).to(device)
            ck = torch.load(ckpt_p, map_location=device, weights_only=False)
            m.load_state_dict(ck["model_state_dict"], strict=True)
            m.eval()
            models[seed] = m

        sweep_results[rec_label] = {}
        for pad_name, pad_type, pad_val in PADDING_SETTINGS:
            # Pre-extract tensors once per padding setting
            cropped_inputs = []
            for item in suite:
                with Image.open(item["img_path"]) as im:
                    img_rgb = im.convert("RGB")
                w, h = item["width"], item["height"]
                img_preds = []
                for p_box, score in op_preds_by_img[item["bname"]]:
                    exp_box = expand_box(p_box, w, h, pad_type, pad_val)
                    if exp_box[2] <= exp_box[0] or exp_box[3] <= exp_box[1]:
                        continue
                    crop_pil = img_rgb.crop(tuple(exp_box))
                    inp_t = tf(crop_pil).unsqueeze(0)
                    img_preds.append((p_box, score, inp_t))
                cropped_inputs.append((item, img_preds))

            per_seed_metrics = {"greedy": [], "beam_train_lex": []}
            for seed in SEEDS:
                model = models[seed]
                totals = {
                    "greedy": [0, 0, 0, 0, 0, 0, 0],
                    "beam_train_lex": [0, 0, 0, 0, 0, 0, 0],
                }
                with torch.no_grad():
                    for item, img_preds in cropped_inputs:
                        preds_g, preds_b = [], []
                        for p_box, score, inp_t in img_preds:
                            logits = model(inp_t.to(device)).float()
                            raw_g = ctc_greedy_decode_batch(logits, idx2tok)[0]
                            eng_g = braille_cells_to_english(raw_g) if target_mode == "braille_cell_65" else raw_g
                            eng_b, _ = ctc_prefix_beam_search_single(
                                logits, idx2tok, target_mode, lexicon=train_lexicon,
                                beam_width=40, lm_weight=2.0, length_penalty=0.2,
                            )
                            preds_g.append((p_box, score, eng_g))
                            preds_b.append((p_box, score, eng_b))

                        for rname, plist in (("greedy", preds_g), ("beam_train_lex", preds_b)):
                            res = evaluate_e2e_image(item["canon_gts"], item["ignore_gts"], plist)
                            for k in range(7):
                                totals[rname][k] += res[k]

                for rname in ("greedy", "beam_train_lex"):
                    tp, fp, fn, m_ok, m_cnt, m_ed, m_ch = totals[rname]
                    prec = tp / max(tp + fp, 1) * 100.0
                    rec = tp / max(tp + fn, 1) * 100.0
                    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                    m_wacc = m_ok / max(m_cnt, 1) * 100.0
                    m_cer = m_ed / max(m_ch, 1)
                    per_seed_metrics[rname].append({
                        "seed": seed,
                        "tp": tp, "fp": fp, "fn": fn,
                        "precision": round(prec, 2),
                        "recall": round(rec, 2),
                        "f1": round(f1, 2),
                        "matched_crops": m_cnt,
                        "matched_word_acc": round(m_wacc, 2),
                        "matched_cer": round(m_cer, 4),
                    })

            agg_pad = {}
            for rname in ("greedy", "beam_train_lex"):
                arr = per_seed_metrics[rname]
                agg_pad[rname] = {
                    "per_seed": arr,
                    "precision_mean": round(float(np.mean([x["precision"] for x in arr])), 2),
                    "precision_std": round(float(np.std([x["precision"] for x in arr], ddof=1)), 2),
                    "recall_mean": round(float(np.mean([x["recall"] for x in arr])), 2),
                    "recall_std": round(float(np.std([x["recall"] for x in arr], ddof=1)), 2),
                    "f1_mean": round(float(np.mean([x["f1"] for x in arr])), 2),
                    "f1_std": round(float(np.std([x["f1"] for x in arr], ddof=1)), 2),
                    "matched_word_acc_mean": round(float(np.mean([x["matched_word_acc"] for x in arr])), 2),
                    "matched_word_acc_std": round(float(np.std([x["matched_word_acc"] for x in arr], ddof=1)), 2),
                    "matched_cer_mean": round(float(np.mean([x["matched_cer"] for x in arr])), 4),
                    "matched_cer_std": round(float(np.std([x["matched_cer"] for x in arr], ddof=1)), 4),
                }
            sweep_results[rec_label][pad_name] = agg_pad

    # 3. Measure true full-image E2E latency on RTX 5060 for both Route B backbones (seed 42)
    tf_rb = make_transform("aspect_pad", is_train=False)
    e2e_lat = {}
    best_paddings = {}
    for lat_label, arm_name, model_cls in (
        ("route_b_cell65_matched_crnn", "aspectpad_cell65_matched_crnn", MatchedBaselineCRNN),
        ("route_b_cell65_ebraillenet", "aspectpad_cell65_ebraillenet", EBrailleNet),
    ):
        best_pad_name = max(sweep_results[lat_label].keys(), key=lambda p: sweep_results[lat_label][p]["beam_train_lex"]["f1_mean"])
        best_paddings[lat_label] = best_pad_name
        best_pad_cfg = next(x for x in PADDING_SETTINGS if x[0] == best_pad_name)

        m_rb = model_cls(num_classes=NUM_CELL_CLASSES, hidden_size=256).to(device)
        m_rb.load_state_dict(torch.load(os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed42", "best_real.pt"), map_location=device, weights_only=False)["model_state_dict"], strict=True)
        m_rb.eval()

        lat_dict = {}
        for dec_mode in ("greedy", "beam_train_lex"):
            runs_ms = []
            for rep in range(3):
                t0 = time.perf_counter()
                with torch.no_grad():
                    for item in suite:
                        res = det_model.predict(source=item["img_path"], conf=0.25, iou=0.45, verbose=False)[0]
                        if res.boxes is not None and len(res.boxes) > 0:
                            with Image.open(item["img_path"]) as im:
                                img_rgb = im.convert("RGB")
                            w, h = img_rgb.size
                            for b in res.boxes.xyxy.cpu().numpy().tolist():
                                eb = expand_box(b, w, h, best_pad_cfg[1], best_pad_cfg[2])
                                if eb[2] <= eb[0] or eb[3] <= eb[1]:
                                    continue
                                inp_t = tf_rb(img_rgb.crop(tuple(eb))).unsqueeze(0).to(device)
                                logits = m_rb(inp_t).float()
                                if dec_mode == "greedy":
                                    _ = braille_cells_to_english(ctc_greedy_decode_batch(logits, IDX2CELL)[0])
                                else:
                                    _ = ctc_prefix_beam_search_single(logits, IDX2CELL, "braille_cell_65", lexicon=train_lexicon, beam_width=40, lm_weight=2.0, length_penalty=0.2)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                runs_ms.append((time.perf_counter() - t0) / len(suite) * 1000.0)
            lat_dict[dec_mode] = {
                "mean_ms_per_image": round(float(np.mean(runs_ms)), 2),
                "std_ms_per_image": round(float(np.std(runs_ms, ddof=1)), 2),
                "raw_runs_ms": [round(x, 2) for x in runs_ms],
            }
        e2e_lat[lat_label] = lat_dict

    out_report = {
        "detector": det_summary,
        "best_route_b_paddings": best_paddings,
        "e2e_latency_on_70_images": e2e_lat,
        "padding_sweep": sweep_results,
    }
    out_p = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "e2e_padding_sweep.json")
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 116)
    print("E2E CASCADED SPOTTING PADDING SWEEP (70 DISJOINT TEST IMAGES, 99 CANONICAL GTs, MEAN +/- STD ACROSS 3 SEEDS)")
    print("=" * 116)
    for rec_label in ("legacy_eng62_matched_crnn", "route_b_cell65_matched_crnn", "route_b_cell65_ebraillenet"):
        print(f"\n--- {rec_label} ---")
        print(f"{'Padding':<12} | {'Greedy F1 (%)':<15} | {'Beam F1 (%)':<15} | {'Beam P (%)':<13} | {'Beam R (%)':<13} | {'Matched WAcc (%)':<16}")
        print("-" * 96)
        for pad_name, _, _ in PADDING_SETTINGS:
            g = sweep_results[rec_label][pad_name]["greedy"]
            b = sweep_results[rec_label][pad_name]["beam_train_lex"]
            print(
                f"{pad_name:<12} | "
                f"{g['f1_mean']:5.2f}±{g['f1_std']:4.2f}    | "
                f"{b['f1_mean']:5.2f}±{b['f1_std']:4.2f}    | "
                f"{b['precision_mean']:5.2f}±{b['precision_std']:4.2f}  | "
                f"{b['recall_mean']:5.2f}±{b['recall_std']:4.2f}  | "
                f"{b['matched_word_acc_mean']:5.2f}±{b['matched_word_acc_std']:4.2f}"
            )
    for lat_label, ld in e2e_lat.items():
        print(f"\n[E2E LATENCY {lat_label} @ {best_paddings[lat_label]}] Greedy={ld['greedy']['mean_ms_per_image']} ms/img | Beam={ld['beam_train_lex']['mean_ms_per_image']} ms/img")
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    main()
