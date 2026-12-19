#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Zero-Retraining Consensus Diagnostics & OOF E2E Operating-Point Transfer
========================================================================

Computes and persists `runs/route_b_q2/q2_p0_diagnostics.json`:
  Part A: 99-Crop Multi-Model Consensus & Residual Error-Budget Decomposition
    - Validates tie-break ordering on val_102 (without touching test_99)
    - Compares single checkpoints, 3-seed within-backbone majority votes,
      deployable 1-seed 3-backbone votes (mean +/- SD), 9-ckpt consensus vote,
      9-ckpt Oracle union, and UEB-2024 physical plaque Oracle ceiling
    - Partitions all 12/99 universal (0/9) failures into physical UEB defects,
      1-3 digit compact numeric codes, and glare/low-contrast words
    - Runs M=70 image-cluster bootstrap (B=10,000) vs single SVTR-Tiny
  Part B: Zero-Leakage 46-Image OOF Operating-Point & Consensus Transfer
    - Exp B1: Joint (tau_det, tau_ctc) threshold calibration strictly on 46 OOF
      validation images, quantifying positive-only CTC OOD confidence on FP boxes
      and unbiased single-shot transfer onto the 70 disjoint test images
    - Exp B2: Multi-seed spatial box clustering (IoU >= 0.5) & minimum-vote gate
      (mv in {1, 2, 3}) selected on 46 OOF validation images and evaluated on 70
      disjoint test images for 3-Seed SVTR-Tiny and 9-Checkpoint Consensus, with
      M=70 image-cluster bootstrap on per-image E2E F1 gains
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


BACKBONE_SPECS = [
    ("ebraillenet", "EBrailleNet", "aspectpad_cell65_ebraillenet", "aspect_pad"),
    ("matched_crnn", "AspectPad-Zero MatchedCRNN", "aspectpad_zero_cell65_matched_crnn", "aspect_pad_zero"),
    ("svtr_tiny", "SVTR-Tiny", "aspectpad_cell65_svtr_tiny", "aspect_pad"),
]
SEEDS = (42, 123, 456)


def compute_iou_xyxy(box_a: list, box_b: list) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def expand_box_rel(box: list, img_w: int, img_h: int, ratio: float) -> list:
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    dx = bw * ratio
    dy = bh * ratio
    return [
        max(0, int(round(box[0] - dx))),
        max(0, int(round(box[1] - dy))),
        min(img_w, int(round(box[2] + dx))),
        min(img_h, int(round(box[3] + dy))),
    ]


def load_val_102_items():
    from dataset.braille_cell_dataset import resolve_ctc_split_file

    eb_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign")
    val_txt = resolve_ctc_split_file(ROOT_DIR, "val")
    items = []
    with open(val_txt, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ps = line.rstrip("\r\n").split("\t")
            items.append((os.path.join(eb_dir, ps[0]), ps[1].strip()))
    assert len(items) == 102, f"Expected 102 val crops, got {len(items)}"
    return items


def deterministic_plurality_vote(votes: list) -> str:
    """Plurality vote with deterministic priority defined by `votes` order."""
    cnt = Counter(votes)
    top_count = cnt.most_common(1)[0][1]
    tied = {w for w, c in cnt.items() if c == top_count}
    for v in votes:
        if v in tied:
            return v
    return votes[0]


def score_vote_predictions(pred_lists: list, sample_meta: list, syn_counts: Counter) -> dict:
    import numpy as np
    from run_route_b_pilot import levenshtein

    n = len(sample_meta)
    assert n == 99
    correct_flags = []
    short_flags = []
    oov_flags = []
    total_ed = 0
    total_chars = 0

    for i, meta in enumerate(sample_meta):
        gt_lower = meta["gt_english"].strip().lower()
        votes = [pl[i]["pred_beam_train_lex"].strip().lower() for pl in pred_lists]
        pred = deterministic_plurality_vote(votes)
        hit = pred == gt_lower
        correct_flags.append(hit)
        total_ed += levenshtein(pred, gt_lower)
        total_chars += max(len(meta["gt_english"].strip()), 1)
        if meta["length_tier"] == "short":
            short_flags.append(hit)
        if not meta["is_iv"] and syn_counts[gt_lower] == 0:
            oov_flags.append(hit)

    assert len(short_flags) == 46 and len(oov_flags) == 48
    return {
        "word_acc": round(float(np.mean(correct_flags) * 100.0), 2),
        "n_correct": int(sum(correct_flags)),
        "short_1_3_acc": round(float(np.mean(short_flags) * 100.0), 2),
        "strict_unseen_oov_acc_n48": round(float(np.mean(oov_flags) * 100.0), 2),
        "cer": round(float(total_ed / max(total_chars, 1)), 4),
        "correct_flags": [bool(x) for x in correct_flags],
    }


def m70_crop_bootstrap(tgt_flags_3seed: list, ref_flags_3seed: list, sample_meta: list, n_boot: int = 10000, rng_seed: int = 20260409) -> dict:
    """M=70 image-cluster bootstrap comparing per-crop vote accuracy vs 3-seed single-model mean."""
    import numpy as np
    from run_route_b_pilot import exact_mcnemar_binomial_p

    cluster_indices = defaultdict(list)
    for i, r in enumerate(sample_meta):
        cluster_indices[r["filename"].split("_")[0]].append(i)
    unique_imgs = sorted(cluster_indices.keys())
    assert len(unique_imgs) == 70

    t_mat = np.array([[1.0 if x else 0.0 for x in fl] for fl in tgt_flags_3seed], dtype=float)
    r_mat = np.array([[1.0 if x else 0.0 for x in fl] for fl in ref_flags_3seed], dtype=float)
    crop_diff = t_mat.mean(axis=0) - r_mat.mean(axis=0)
    c_sums = np.array([crop_diff[cluster_indices[k]].sum() for k in unique_imgs], dtype=float)
    c_lens = np.array([len(cluster_indices[k]) for k in unique_imgs], dtype=float)
    obs_gain = float(crop_diff.mean() * 100.0)

    rng = np.random.default_rng(rng_seed)
    boot_gains = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, 70, size=70)
        boot_gains[b] = (c_sums[idx].sum() / c_lens[idx].sum()) * 100.0

    zc = int(min(np.sum(boot_gains <= 0.0), np.sum(boot_gains >= 0.0)))
    p_boot = max(1.0 / n_boot, min(1.0, 2.0 * zc / float(n_boot)))
    maj_ref = (r_mat.sum(axis=0) >= 2.0).tolist()
    maj_tgt = (t_mat.sum(axis=0) >= 2.0).tolist()
    mcn = exact_mcnemar_binomial_p(maj_tgt, maj_ref)
    return {
        "observed_gain_pp": round(obs_gain, 2),
        "ci_95_pp": [round(float(np.percentile(boot_gains, 2.5)), 2), round(float(np.percentile(boot_gains, 97.5)), 2)],
        "two_sided_p": float(p_boot),
        "n99_mcnemar_p": float(mcn["p_value"]),
        "n99_mcnemar": mcn,
    }


def evaluate_val_102_priorities(rec_models: dict, val_crops: list, train_lex: set, idx2tok: list, device) -> dict:
    """Compute Val-102 Beam WAcc per backbone to establish leak-free vote priority."""
    import numpy as np
    import torch
    from PIL import Image
    from dataset.braille_cell_dataset import make_transform
    from run_route_b_pilot import ctc_prefix_beam_search_single

    tfs = {
        "aspect_pad": make_transform("aspect_pad", is_train=False),
        "aspect_pad_zero": make_transform("aspect_pad_zero", is_train=False),
    }
    val_summary = {}
    for b_key, label, _, gm in BACKBONE_SPECS:
        tf = tfs[gm]
        accs = []
        for s in SEEDS:
            m = rec_models[(b_key, s)]
            ok = 0
            with torch.no_grad():
                for cp, gt in val_crops:
                    with Image.open(cp) as im:
                        rgb = im.convert("RGB")
                    lg = m(tf(rgb).unsqueeze(0).to(device)).float()
                    eng, _ = ctc_prefix_beam_search_single(
                        lg, idx2tok, "braille_cell_65", lexicon=train_lex,
                        beam_width=40, lm_weight=2.0, length_penalty=0.2,
                    )
                    if eng.strip().lower() == gt.strip().lower():
                        ok += 1
            accs.append(round(ok / len(val_crops) * 100.0, 2))
        val_summary[b_key] = {
            "label": label,
            "mean": round(float(np.mean(accs)), 2),
            "std": round(float(np.std(accs, ddof=1)), 2),
            "values": accs,
        }
    priority = sorted(val_summary.keys(), key=lambda k: -val_summary[k]["mean"])
    return {"per_backbone": val_summary, "priority_order": priority}


def load_eval_test_99(arm_name: str, seed: int) -> dict:
    p_p2 = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed{seed}", "eval_test_99.json")
    p_q2 = os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", f"{arm_name}_seed{seed}", "eval_test_99.json")
    p = p_p2 if os.path.exists(p_p2) else p_q2
    assert os.path.exists(p), f"Missing eval json for {arm_name} seed {seed}"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_syn_vocab_counts() -> Counter:
    lbl_p = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "synthetic", "labels.txt")
    syn_counts = Counter()
    with open(lbl_p, "r", encoding="utf-8") as f:
        for line in f:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                syn_counts[ps[1].strip().lower()] += 1
    return syn_counts


def run_part_a_crop_consensus(master: dict, val_priority: dict, syn_counts: Counter) -> dict:
    import numpy as np
    from utils.ueb_translator import braille_cells_to_english

    per_arm_samples = {}
    for b_key, _, arm_name, _ in BACKBONE_SPECS:
        per_arm_samples[b_key] = [load_eval_test_99(arm_name, s)["per_sample"] for s in SEEDS]

    sample_meta = per_arm_samples["svtr_tiny"][0]
    order = val_priority["priority_order"]
    prof = master["arch_profile"]
    lat_map = {
        "ebraillenet": float(prof["EBrailleNet"]["forward_ms_per_crop_mean"]),
        "matched_crnn": float(prof["MatchedBaselineCRNN"]["forward_ms_per_crop_mean"]),
        "svtr_tiny": float(prof["SVTRTiny"]["forward_ms_per_crop_mean"]),
    }

    single_metrics = {}
    for b_key, label, _, _ in BACKBONE_SPECS:
        ms = [score_vote_predictions([per_arm_samples[b_key][si]], sample_meta, syn_counts) for si in range(3)]
        single_metrics[b_key] = {
            "label": label,
            "val_102_wacc_mean": val_priority["per_backbone"][b_key]["mean"],
            "test_99_wacc_mean": round(float(np.mean([x["word_acc"] for x in ms])), 2),
            "test_99_wacc_std": round(float(np.std([x["word_acc"] for x in ms], ddof=1)), 2),
            "short_1_3_mean": round(float(np.mean([x["short_1_3_acc"] for x in ms])), 2),
            "strict_oov_mean": round(float(np.mean([x["strict_unseen_oov_acc_n48"] for x in ms])), 2),
            "cer_mean": round(float(np.mean([x["cer"] for x in ms])), 4),
            "latency_ms_per_crop": round(lat_map[b_key], 2),
        }

    svtr_single_flags = [
        score_vote_predictions([per_arm_samples["svtr_tiny"][si]], sample_meta, syn_counts)["correct_flags"]
        for si in range(3)
    ]

    within_3seed = {}
    for b_key, label, _, _ in BACKBONE_SPECS:
        res = score_vote_predictions(per_arm_samples[b_key], sample_meta, syn_counts)
        res_clean = {k: v for k, v in res.items() if k != "correct_flags"}
        res_clean["label"] = f"{label} (3-Seed Vote)"
        res_clean["latency_ms_per_crop"] = round(3.0 * lat_map[b_key], 2)
        res_clean["vs_svtr_single_m70"] = m70_crop_bootstrap([res["correct_flags"]] * 3, svtr_single_flags, sample_meta)
        within_3seed[b_key] = res_clean

    seed_3arch_runs = []
    seed_3arch_flags = []
    for si in range(3):
        plist = [per_arm_samples[bk][si] for bk in order]
        r = score_vote_predictions(plist, sample_meta, syn_counts)
        seed_3arch_flags.append(r["correct_flags"])
        seed_3arch_runs.append({k: v for k, v in r.items() if k != "correct_flags"})
    hetero_1seed = {
        "priority_order": order,
        "word_acc_mean": round(float(np.mean([x["word_acc"] for x in seed_3arch_runs])), 2),
        "word_acc_std": round(float(np.std([x["word_acc"] for x in seed_3arch_runs], ddof=1)), 2),
        "short_1_3_mean": round(float(np.mean([x["short_1_3_acc"] for x in seed_3arch_runs])), 2),
        "strict_oov_mean": round(float(np.mean([x["strict_unseen_oov_acc_n48"] for x in seed_3arch_runs])), 2),
        "cer_mean": round(float(np.mean([x["cer"] for x in seed_3arch_runs])), 4),
        "latency_ms_per_crop": round(sum(lat_map.values()), 2),
        "per_seed": seed_3arch_runs,
        "vs_svtr_single_m70": m70_crop_bootstrap(seed_3arch_flags, svtr_single_flags, sample_meta),
    }

    ordered_9 = [per_arm_samples[bk][si] for bk in order for si in range(3)]
    cons_9 = score_vote_predictions(ordered_9, sample_meta, syn_counts)
    cons_9_clean = {k: v for k, v in cons_9.items() if k != "correct_flags"}
    cons_9_clean["latency_ms_per_crop"] = round(3.0 * sum(lat_map.values()), 2)
    cons_9_clean["vs_svtr_single_m70"] = m70_crop_bootstrap([cons_9["correct_flags"]] * 3, svtr_single_flags, sample_meta)

    union_correct = 0
    universal_failures = []
    ueb_oracle_ok = 0
    for i, meta in enumerate(sample_meta):
        gt_l = meta["gt_english"].strip().lower()
        ueb_out = braille_cells_to_english(meta["gt_braille"]).strip().lower()
        ueb_hit = ueb_out == gt_l
        if ueb_hit:
            ueb_oracle_ok += 1
        any_ok = any(bool(pl[i]["correct_beam_train_lex"]) for pl in ordered_9)
        if any_ok:
            union_correct += 1
        else:
            is_compact_num = gt_l.isdigit() and len(gt_l) <= 3 and ueb_hit
            cause = (
                "physical_plaque_ueb_defect"
                if not ueb_hit
                else ("compact_1_3_digit_numeric" if is_compact_num else "specular_or_low_contrast_word")
            )
            universal_failures.append({
                "filename": meta["filename"],
                "gt_english": meta["gt_english"],
                "gt_braille": meta["gt_braille"],
                "ueb_oracle_english": braille_cells_to_english(meta["gt_braille"]),
                "svtr_seed42_pred": per_arm_samples["svtr_tiny"][0][i]["pred_beam_train_lex"],
                "cause_group": cause,
            })

    cause_counts = Counter(x["cause_group"] for x in universal_failures)
    return {
        "val_priority": val_priority,
        "single_backbone_3seed": single_metrics,
        "within_backbone_3seed_vote": within_3seed,
        "deployable_1seed_3backbone_vote": hetero_1seed,
        "consensus_9ckpt_vote": cons_9_clean,
        "oracle_union_9ckpt": {
            "n_correct": union_correct,
            "word_acc": round(union_correct / 99.0 * 100.0, 2),
        },
        "ueb_physical_oracle": {
            "n_correct": ueb_oracle_ok,
            "word_acc": round(ueb_oracle_ok / 99.0 * 100.0, 2),
        },
        "universal_failures_0_of_9": {
            "total": len(universal_failures),
            "pct_of_test99": round(len(universal_failures) / 99.0 * 100.0, 2),
            "cause_counts": dict(cause_counts),
            "items": universal_failures,
        },
    }


def fuse_multiseed_boxes(box_dict: dict, bname: str, min_votes: int) -> list:
    import numpy as np

    pool = [(s, bx, cf) for s in SEEDS for bx, cf in box_dict[s][bname]]
    pool.sort(key=lambda x: -x[2])
    clusters = []
    for s, bx, cf in pool:
        placed = False
        for cl in clusters:
            if s not in cl["seeds"] and compute_iou_xyxy(bx, cl["mean_box"]) >= 0.5:
                cl["seeds"].add(s)
                cl["boxes"].append(bx)
                cl["confs"].append(cf)
                w = np.array(cl["confs"], dtype=float)[:, None]
                cl["mean_box"] = (np.sum(np.array(cl["boxes"], dtype=float) * w, axis=0) / np.sum(w)).tolist()
                placed = True
                break
        if not placed:
            clusters.append({"seeds": {s}, "boxes": [bx], "confs": [cf], "mean_box": bx})
    kept = [(cl["mean_box"], float(np.mean(cl["confs"]))) for cl in clusters if len(cl["seeds"]) >= min_votes]
    kept.sort(key=lambda x: -x[1])
    return kept


def pack_e2e_counts(tp: int, fp_i: int, fp_s: int, fn: int, mok: int, mcnt: int, med: int, mch: int) -> dict:
    p = tp / max(tp + fp_i, 1) * 100.0
    r = tp / max(tp + fn, 1) * 100.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    ps = tp / max(tp + fp_s, 1) * 100.0
    sf1 = (2.0 * ps * r / (ps + r)) if (ps + r) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp_icdar": int(fp_i),
        "fp_strict": int(fp_s),
        "fn": int(fn),
        "precision": round(p, 2),
        "recall": round(r, 2),
        "f1": round(f1, 2),
        "strict_precision": round(ps, 2),
        "strict_f1": round(sf1, 2),
        "matched_word_acc": round(mok / max(mcnt, 1) * 100.0, 2),
        "matched_cer": round(med / max(mch, 1), 4),
    }


def evaluate_filtered_e2e_grid(suite: list, cache: dict, pair_keys: list, dc_th: float, ac_th: float, non_empty: bool, eval_img_fn) -> dict:
    import numpy as np

    per_run = []
    per_img_tp_sum = np.zeros(len(suite), dtype=float)
    per_img_f1_sum = np.zeros(len(suite), dtype=float)
    for pk in pair_keys:
        tp = fp_i = fp_s = fn = mok = mcnt = med = mch = 0
        for idx, it in enumerate(suite):
            filt = [
                (pb, sc, eng)
                for (pb, sc, eng, ac) in cache[pk][it["bname"]]
                if sc >= dc_th and ac >= ac_th and (not non_empty or len(eng.strip()) >= 1)
            ]
            res = eval_img_fn(it["canon_gts"], it["ignore_gts"], filt)
            tp += res[0]
            fp_i += res[1]
            fp_s += res[2]
            fn += res[3]
            mok += res[4]
            mcnt += res[5]
            med += res[6]
            mch += res[7]
            ip = res[0] / max(res[0] + res[1], 1)
            ir = res[0] / max(res[0] + res[3], 1)
            per_img_tp_sum[idx] += res[0]
            per_img_f1_sum[idx] += (2.0 * ip * ir / (ip + ir) * 100.0) if (ip + ir) > 0 else 0.0
        per_run.append(pack_e2e_counts(tp, fp_i, fp_s, fn, mok, mcnt, med, mch))

    n_runs = len(pair_keys)
    summary = {}
    for k in ("f1", "precision", "recall", "strict_f1", "matched_word_acc"):
        arr = np.array([x[k] for x in per_run], dtype=float)
        summary[f"{k}_mean"] = round(float(np.mean(arr)), 2)
        summary[f"{k}_std"] = round(float(np.std(arr, ddof=1)) if n_runs > 1 else 0.0, 2)
    summary["per_image_mean_tp"] = (per_img_tp_sum / float(n_runs)).tolist()
    summary["per_image_mean_f1"] = (per_img_f1_sum / float(n_runs)).tolist()
    return summary


def m70_e2e_bootstrap(tgt_vec: list, ref_vec: list, n_boot: int = 10000, rng_seed: int = 20260409) -> dict:
    import numpy as np

    diff = np.array(tgt_vec, dtype=float) - np.array(ref_vec, dtype=float)
    n_imgs = len(diff)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(rng_seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_imgs, size=n_imgs)
        boot[b] = float(np.mean(diff[idx]))
    zc = int(min(np.sum(boot <= 0.0), np.sum(boot >= 0.0)))
    p_boot = max(1.0 / n_boot, min(1.0, 2.0 * zc / float(n_boot)))
    return {
        "observed_mean_diff": round(obs, 3),
        "ci_95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        "two_sided_p": float(p_boot),
    }


def run_part_b_oof_and_consensus(rec_models: dict, val_suite: list, test_suite: list, order: list, train_lex: set, idx2tok: list, device) -> dict:
    import numpy as np
    import torch
    from PIL import Image
    from ultralytics import YOLO
    from dataset.braille_cell_dataset import make_transform
    from run_route_b_pilot import ctc_prefix_beam_search_single
    from evaluate_e2e_q2_rigorous import evaluate_e2e_image_both

    tfs = {
        "aspect_pad": make_transform("aspect_pad", is_train=False),
        "aspect_pad_zero": make_transform("aspect_pad_zero", is_train=False),
    }
    tf_svtr = tfs["aspect_pad"]

    val_det_05 = {s: {} for s in SEEDS}
    for s in SEEDS:
        for k in range(5):
            sub = [it for it in val_suite if it["oof_fold"] == k]
            if not sub:
                continue
            yd = YOLO(os.path.join(ROOT_DIR, "runs", "v8_nested", f"fold{k}_seed{s}", "detector_baseline", "weights", "best.pt"))
            for it in sub:
                res = yd.predict(source=it["img_path"], conf=0.05, iou=0.45, verbose=False)[0]
                bxs = []
                if res.boxes is not None and len(res.boxes) > 0:
                    xy, cf = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
                    for idx in np.argsort(-cf):
                        bxs.append((xy[idx].tolist(), float(cf[idx])))
                val_det_05[s][it["bname"]] = bxs

    test_det_05 = {s: {} for s in SEEDS}
    for s in SEEDS:
        yd = YOLO(os.path.join(ROOT_DIR, "runs", "v8_nested", f"fold0_seed{s}", "detector_baseline", "weights", "best.pt"))
        for it in test_suite:
            res = yd.predict(source=it["img_path"], conf=0.05, iou=0.45, verbose=False)[0]
            bxs = []
            if res.boxes is not None and len(res.boxes) > 0:
                xy, cf = res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()
                for idx in np.argsort(-cf):
                    bxs.append((xy[idx].tolist(), float(cf[idx])))
            test_det_05[s][it["bname"]] = bxs

    def _cache_svtr(suite, det_dict, pair_keys):
        out = {}
        with torch.no_grad():
            for sd, sr in pair_keys:
                m_sv = rec_models[("svtr_tiny", sr)]
                recs = {}
                for it in suite:
                    arr = []
                    bxs = det_dict[sd][it["bname"]]
                    if bxs:
                        with Image.open(it["img_path"]) as im:
                            rgb = im.convert("RGB")
                        w, h = rgb.size
                        for pb, sc in bxs:
                            eb = expand_box_rel(pb, w, h, 0.20)
                            if eb[2] <= eb[0] or eb[3] <= eb[1]:
                                continue
                            lg = m_sv(tf_svtr(rgb.crop(tuple(eb))).unsqueeze(0).to(device)).float()
                            probs = torch.softmax(lg[:, 0, :], dim=-1)
                            top_cls = probs.argmax(dim=-1)
                            act = probs[top_cls != 0].max(dim=-1).values
                            act_conf = float(act.mean().item()) if len(act) > 0 else 0.0
                            eng_b, _ = ctc_prefix_beam_search_single(
                                lg, idx2tok, "braille_cell_65", lexicon=train_lex,
                                beam_width=40, lm_weight=2.0, length_penalty=0.2,
                            )
                            arr.append((pb, sc, eng_b, act_conf))
                    recs[it["bname"]] = arr
                out[(sd, sr)] = recs
        return out

    paired_keys = [(s, s) for s in SEEDS]
    grid_keys = [(sd, sr) for sd in SEEDS for sr in SEEDS]
    val_cache = _cache_svtr(val_suite, val_det_05, paired_keys)
    test_cache = _cache_svtr(test_suite, test_det_05, grid_keys)

    tp_confs, fp_confs = [], []
    for s in SEEDS:
        for it in val_suite:
            for pb, sc, eng, ac in val_cache[(s, s)][it["bname"]]:
                if sc < 0.25:
                    continue
                matched_gt = None
                best_iou = 0.0
                for g in it["canon_gts"]:
                    v = compute_iou_xyxy(pb, g["bbox"])
                    if v > best_iou:
                        best_iou, matched_gt = v, g
                if best_iou >= 0.5 and matched_gt is not None and eng.strip().lower() == matched_gt["text"].strip().lower():
                    tp_confs.append(ac)
                elif best_iou < 0.5 and not any(compute_iou_xyxy(pb, ib) >= 0.5 for ib in it["ignore_gts"]):
                    fp_confs.append(ac)

    best_val_f1 = -1.0
    best_cfg = None
    best_val_stats = None
    for dc in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        for ac in (0.0, 0.40, 0.50, 0.60, 0.70, 0.80):
            st = evaluate_filtered_e2e_grid(val_suite, val_cache, paired_keys, dc, ac, True, evaluate_e2e_image_both)
            if st["f1_mean"] > best_val_f1:
                best_val_f1 = st["f1_mean"]
                best_cfg = (dc, ac)
                best_val_stats = st

    dc_star, ac_star = best_cfg
    val_def = evaluate_filtered_e2e_grid(val_suite, val_cache, paired_keys, 0.25, 0.0, False, evaluate_e2e_image_both)
    test_p_def = evaluate_filtered_e2e_grid(test_suite, test_cache, paired_keys, 0.25, 0.0, False, evaluate_e2e_image_both)
    test_p_sel = evaluate_filtered_e2e_grid(test_suite, test_cache, paired_keys, dc_star, ac_star, True, evaluate_e2e_image_both)
    test_g_def = evaluate_filtered_e2e_grid(test_suite, test_cache, grid_keys, 0.25, 0.0, False, evaluate_e2e_image_both)
    test_g_sel = evaluate_filtered_e2e_grid(test_suite, test_cache, grid_keys, dc_star, ac_star, True, evaluate_e2e_image_both)

    def _strip_vecs(d):
        return {k: v for k, v in d.items() if not k.startswith("per_image_")}

    exp_b1 = {
        "val_oof_ctc_confidence_audit": {
            "tp_box_mean_act_conf": round(float(np.mean(tp_confs)), 4) if tp_confs else 0.0,
            "fp_bg_box_mean_act_conf": round(float(np.mean(fp_confs)), 4) if fp_confs else 0.0,
            "n_tp": len(tp_confs),
            "n_fp_bg": len(fp_confs),
        },
        "selected_tau_det": dc_star,
        "selected_tau_ctc": ac_star,
        "val_oof_default_025": _strip_vecs(val_def),
        "val_oof_selected": _strip_vecs(best_val_stats),
        "test70_paired_default_025": _strip_vecs(test_p_def),
        "test70_paired_at_val_selected": _strip_vecs(test_p_sel),
        "test70_grid9_default_025": _strip_vecs(test_g_def),
        "test70_grid9_at_val_selected": _strip_vecs(test_g_sel),
    }

    val_det_25 = {s: {bn: [(bx, sc) for bx, sc in bxs if sc >= 0.25] for bn, bxs in val_det_05[s].items()} for s in SEEDS}
    test_det_25 = {s: {bn: [(bx, sc) for bx, sc in bxs if sc >= 0.25] for bn, bxs in test_det_05[s].items()} for s in SEEDS}

    spec_by_key = {k: gm for k, _, _, gm in BACKBONE_SPECS}
    rec_sv3 = [(rec_models[("svtr_tiny", s)], tf_svtr) for s in SEEDS]
    rec_9 = [(rec_models[(bk, s)], tfs[spec_by_key[bk]]) for bk in order for s in SEEDS]

    def _eval_consensus(suite, box_dict, voter_list, mv: int):
        tp = fp_i = fp_s = fn = mok = mcnt = med = mch = 0
        img_tp, img_f1 = [], []
        with torch.no_grad():
            for it in suite:
                bxs = fuse_multiseed_boxes(box_dict, it["bname"], min_votes=mv)
                preds = []
                if bxs:
                    with Image.open(it["img_path"]) as im:
                        rgb = im.convert("RGB")
                    w, h = rgb.size
                    for pb, sc in bxs:
                        eb = expand_box_rel(pb, w, h, 0.20)
                        if eb[2] <= eb[0] or eb[3] <= eb[1]:
                            continue
                        crop_im = rgb.crop(tuple(eb))
                        votes = []
                        for m_rec, tf_cur in voter_list:
                            lg = m_rec(tf_cur(crop_im).unsqueeze(0).to(device)).float()
                            eng_b, _ = ctc_prefix_beam_search_single(
                                lg, idx2tok, "braille_cell_65", lexicon=train_lex,
                                beam_width=40, lm_weight=2.0, length_penalty=0.2,
                            )
                            votes.append(eng_b.strip().lower())
                        preds.append((pb, sc, deterministic_plurality_vote(votes)))
                r = evaluate_e2e_image_both(it["canon_gts"], it["ignore_gts"], preds)
                tp += r[0]
                fp_i += r[1]
                fp_s += r[2]
                fn += r[3]
                mok += r[4]
                mcnt += r[5]
                med += r[6]
                mch += r[7]
                ip = r[0] / max(r[0] + r[1], 1)
                ir = r[0] / max(r[0] + r[3], 1)
                img_tp.append(float(r[0]))
                img_f1.append((2.0 * ip * ir / (ip + ir) * 100.0) if (ip + ir) > 0 else 0.0)
        res = pack_e2e_counts(tp, fp_i, fp_s, fn, mok, mcnt, med, mch)
        res["per_image_tp"] = img_tp
        res["per_image_f1"] = img_f1
        return res

    exp_b2 = {}
    for voter_name, vlist in [("svtr_3seed_vote", rec_sv3), ("hetero_9ckpt_vote", rec_9)]:
        sweep = {}
        best_mv = None
        best_vf1 = -1.0
        for mv in (1, 2, 3):
            rv = _eval_consensus(val_suite, val_det_25, vlist, mv)
            rt = _eval_consensus(test_suite, test_det_25, vlist, mv)
            rt["vs_svtr_single_m70_f1"] = m70_e2e_bootstrap(rt["per_image_f1"], test_g_def["per_image_mean_f1"])
            rt["vs_svtr_single_m70_tp"] = m70_e2e_bootstrap(rt["per_image_tp"], test_g_def["per_image_mean_tp"])
            if rv["f1"] > best_vf1:
                best_vf1 = rv["f1"]
                best_mv = mv
            sweep[f"mv_{mv}_of_3"] = {
                "val_oof": {k: v for k, v in rv.items() if not k.startswith("per_image_")},
                "test70": {k: v for k, v in rt.items() if not k.startswith("per_image_")},
            }
        exp_b2[voter_name] = {"oof_selected_mv": best_mv, "sweep": sweep}

    return {"exp_b1_oof_threshold_transfer": exp_b1, "exp_b2_multiseed_box_consensus": exp_b2}


def parse_args():
    parser = argparse.ArgumentParser(description="Run zero-retraining consensus and OOF E2E transfer diagnostics.")
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_p0_diagnostics.json"),
        help="Output JSON path for P0 diagnostic audit results.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from run_route_b_pilot import build_train_lexicon, get_idx2tok
    from run_route_b_q2_suite import build_q2_model
    from evaluate_e2e_q2_rigorous import load_disjoint_test_suite_rigorous, load_oof_val_suite, resolve_rec_ckpt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    master_p = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_master_audit.json")
    with open(master_p, "r", encoding="utf-8") as f:
        master = json.load(f)

    syn_counts = load_syn_vocab_counts()
    train_lex = build_train_lexicon()
    idx2tok, num_classes = get_idx2tok("braille_cell_65")
    val_crops = load_val_102_items()
    val_suite = load_oof_val_suite()
    test_suite = load_disjoint_test_suite_rigorous()

    rec_models = {}
    for b_key, _, arm_name, _ in BACKBONE_SPECS:
        for s in SEEDS:
            ckpt_p = resolve_rec_ckpt(arm_name, s)
            assert os.path.exists(ckpt_p), f"Missing checkpoint: {ckpt_p}"
            m = build_q2_model(b_key, num_classes).to(device)
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            m.load_state_dict(ckpt["model_state_dict"], strict=True)
            m.eval()
            rec_models[(b_key, s)] = m

    val_priority = evaluate_val_102_priorities(rec_models, val_crops, train_lex, idx2tok, device)
    print(f"[VAL-102 PRIORITY] {val_priority['priority_order']} | {val_priority['per_backbone']}")

    part_a = run_part_a_crop_consensus(master, val_priority, syn_counts)
    print(
        f"[PART A CROPS] 1-Seed 3-Backbone={part_a['deployable_1seed_3backbone_vote']['word_acc_mean']:.2f}±{part_a['deployable_1seed_3backbone_vote']['word_acc_std']:.2f}% | "
        f"9-Ckpt Consensus={part_a['consensus_9ckpt_vote']['word_acc']:.2f}% | "
        f"9-Ckpt Union={part_a['oracle_union_9ckpt']['word_acc']:.2f}% | "
        f"UEB Ceiling={part_a['ueb_physical_oracle']['word_acc']:.2f}%"
    )

    part_b = run_part_b_oof_and_consensus(rec_models, val_suite, test_suite, val_priority["priority_order"], train_lex, idx2tok, device)
    b1 = part_b["exp_b1_oof_threshold_transfer"]
    b2 = part_b["exp_b2_multiseed_box_consensus"]
    print(
        f"[PART B1 OOF THRESH] Val-selected (tau_det*={b1['selected_tau_det']}, tau_ctc*={b1['selected_tau_ctc']}): "
        f"Val F1 {b1['val_oof_default_025']['f1_mean']:.2f}%->{b1['val_oof_selected']['f1_mean']:.2f}% | "
        f"Test Grid9 F1 {b1['test70_grid9_default_025']['f1_mean']:.2f}%->{b1['test70_grid9_at_val_selected']['f1_mean']:.2f}%"
    )
    for vn in ("svtr_3seed_vote", "hetero_9ckpt_vote"):
        mv_s = b2[vn]["oof_selected_mv"]
        print(
            f"[PART B2 {vn}] OOF mv*={mv_s}/3: "
            f"Val F1={b2[vn]['sweep'][f'mv_{mv_s}_of_3']['val_oof']['f1']:.2f}% -> "
            f"Test F1={b2[vn]['sweep'][f'mv_{mv_s}_of_3']['test70']['f1']:.2f}% | "
            f"mv=2/3 Test F1={b2[vn]['sweep']['mv_2_of_3']['test70']['f1']:.2f}%"
        )

    out_payload = {
        "crop_consensus_and_error_budget": part_a,
        "e2e_oof_and_consensus": part_b,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved P0 diagnostic audit -> {args.out}")


if __name__ == "__main__":
    main()
