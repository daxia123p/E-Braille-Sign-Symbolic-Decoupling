#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B Q2 Step 4: Validation-Only Beam Search Hyperparameter Tuning (No Test Leakage)
========================================================================================

For all 11 Arms x 3 Seeds (33 models):
1. Runs best_real.pt once on the 102 real validation crops (val.txt) and extracts top-40
   acoustic CTC prefix candidates.
2. Sweeps length_penalty alpha in [0.0, 0.2, 0.4] x lm_weight lambda in [0.5, 1.0, 1.5, 2.0, 3.0]
   strictly on the 102 validation crops (maximizing 3-seed mean val word_acc, breaking ties by
   lowest 3-seed mean val CER).
3. Selects optimal (alpha*, lambda*) per target paradigm (english_62 vs braille_cell_65) AND per arm.
4. Evaluates frozen val-selected (alpha*, lambda*) once on the 99 held-out test crops alongside
   the fixed (alpha=0.2, lambda=2.0) baseline.
5. Saves complete results + per-sample correctness flags to runs/route_b_q2/q2_val_beam_tuning.json.
"""

import os
import sys
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from dataset.braille_cell_dataset import BrailleCropBenchmarkDataset, collate_fn_route_b
from utils.decoder import extract_beam_candidates, rescore_beam_candidates
from utils.ueb_translator import clean_braille_cells
from run_route_b_pilot import levenshtein, build_train_lexicon, get_idx2tok
from run_route_b_q2_suite import (
    ALL_Q2_ARMS,
    PHASE2_REUSED_ARMS,
    SEEDS,
    build_q2_model,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ALPHA_GRID = [0.0, 0.2, 0.4]
LAMBDA_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]


def resolve_ckpt_and_eval(arm_name: str, seed: int):
    if arm_name in PHASE2_REUSED_ARMS:
        base = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed{seed}")
    else:
        base = os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", f"{arm_name}_seed{seed}")
    return os.path.join(base, "best_real.pt"), os.path.join(base, "eval_test_99.json")


def extract_beam_candidates_batch(logits_single: torch.Tensor, idx2tok: dict, beam_width: int = 40):
    """Run exact CTC prefix beam search once and return top-beam_width (raw_str, log_prob) candidates."""
    return extract_beam_candidates(logits_single, idx2tok, beam_width=beam_width)


def rescore_candidates(candidates, target_mode: str, train_lexicon: set, alpha: float, lm_weight: float):
    return rescore_beam_candidates(
        candidates,
        target_mode=target_mode,
        lexicon=train_lexicon,
        length_penalty=alpha,
        lm_weight=lm_weight,
    )


def collect_split_candidates(model, loader, device, idx2tok):
    records = []
    model.eval()
    with torch.no_grad():
        for idx_s, (img_t, _, _, _, eng_gts, braille_gts, fnames) in enumerate(loader):
            img_t = img_t.to(device)
            logits = model(img_t).float()
            cands = extract_beam_candidates_batch(logits, idx2tok, beam_width=40)
            records.append({
                "sample_id": idx_s,
                "filename": fnames[0],
                "gt_english": eng_gts[0],
                "gt_braille": clean_braille_cells(braille_gts[0]),
                "candidates": cands,
            })
    return records


def score_split(records, target_mode: str, train_lexicon: set, alpha: float, lm_weight: float, keep_per_sample: bool = False):
    total = len(records)
    correct = 0
    edits = 0
    total_chars = 0
    iv_ok, iv_n = 0, 0
    oov_ok, oov_n = 0, 0
    cell_ok, cell_ed, total_cells = 0, 0, 0
    per_sample = []

    for r in records:
        gt_eng = r["gt_english"]
        gt_braille = r["gt_braille"]
        is_iv = gt_eng.lower() in train_lexicon
        pred_eng, pred_raw = rescore_candidates(r["candidates"], target_mode, train_lexicon, alpha, lm_weight)
        ok = pred_eng.lower() == gt_eng.lower()
        ed = levenshtein(pred_eng.lower(), gt_eng.lower())

        correct += int(ok)
        edits += ed
        total_chars += len(gt_eng)
        if is_iv:
            iv_n += 1
            iv_ok += int(ok)
        else:
            oov_n += 1
            oov_ok += int(ok)

        c_exact = False
        c_ed = 0
        if target_mode == "braille_cell_65":
            cleaned_raw = clean_braille_cells(pred_raw)
            c_exact = cleaned_raw == gt_braille
            c_ed = levenshtein(cleaned_raw, gt_braille)
            cell_ok += int(c_exact)
            cell_ed += c_ed
            total_cells += len(gt_braille)

        if keep_per_sample:
            item = {
                "sample_id": r["sample_id"],
                "filename": r["filename"],
                "gt_english": gt_eng,
                "is_iv": is_iv,
                "pred_eng": pred_eng,
                "pred_raw": pred_raw,
                "correct": ok,
                "ed": ed,
            }
            if target_mode == "braille_cell_65":
                item["cell_exact"] = c_exact
                item["cell_ed"] = c_ed
            per_sample.append(item)

    out = {
        "total": total,
        "correct": correct,
        "word_acc": round(correct / max(total, 1) * 100.0, 2),
        "cer": round(edits / max(total_chars, 1), 4),
        "iv_acc": round(iv_ok / max(iv_n, 1) * 100.0, 2),
        "oov_acc": round(oov_ok / max(oov_n, 1) * 100.0, 2),
    }
    if target_mode == "braille_cell_65":
        out["cell_exact_acc"] = round(cell_ok / max(total, 1) * 100.0, 2)
        out["bcer"] = round(cell_ed / max(total_cells, 1), 4)
    if keep_per_sample:
        out["per_sample"] = per_sample
    return out


def mean_std(vals):
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "values": [round(float(x), 4) for x in arr],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    train_lexicon = build_train_lexicon()

    loader_cache = {}
    val_cands_by_arm_seed = {}
    test_cands_by_arm_seed = {}

    for arm_name, cfg in ALL_Q2_ARMS.items():
        gm, tm, arch = cfg["geom_mode"], cfg["target_mode"], cfg["arch"]
        idx2tok, num_classes = get_idx2tok(tm)
        key_ds = (gm, tm)
        if key_ds not in loader_cache:
            val_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "val", gm, tm, is_train=False)
            test_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "test", gm, tm, is_train=False)
            loader_cache[key_ds] = (
                DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn_route_b),
                DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn_route_b),
            )
        val_loader, test_loader = loader_cache[key_ds]

        val_cands_by_arm_seed[arm_name] = {}
        test_cands_by_arm_seed[arm_name] = {}
        for seed in SEEDS:
            ckpt_p, _ = resolve_ckpt_and_eval(arm_name, seed)
            assert os.path.exists(ckpt_p), f"Missing checkpoint: {ckpt_p}"
            model = build_q2_model(arch, num_classes).to(device)
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            val_cands_by_arm_seed[arm_name][seed] = collect_split_candidates(model, val_loader, device, idx2tok)
            test_cands_by_arm_seed[arm_name][seed] = collect_split_candidates(model, test_loader, device, idx2tok)
        print(f"[EXTRACTED VAL(102) & TEST(99) BEAM CANDIDATES] {arm_name} (3 seeds)")

    # Grid search strictly on 102 validation crops
    val_grid = {}
    arm_best_params = {}
    for arm_name, cfg in ALL_Q2_ARMS.items():
        tm = cfg["target_mode"]
        val_grid[arm_name] = {}
        best_key = (-1.0, -float("inf"))
        best_pair = None
        for alpha in ALPHA_GRID:
            for lm_w in LAMBDA_GRID:
                gkey = f"a{alpha}_l{lm_w}"
                seed_res = [
                    score_split(val_cands_by_arm_seed[arm_name][s], tm, train_lexicon, alpha, lm_w, keep_per_sample=False)
                    for s in SEEDS
                ]
                wacc_ms = mean_std([r["word_acc"] for r in seed_res])
                cer_ms = mean_std([r["cer"] for r in seed_res])
                val_grid[arm_name][gkey] = {
                    "alpha": alpha,
                    "lm_weight": lm_w,
                    "val_word_acc": wacc_ms,
                    "val_cer": cer_ms,
                }
                cand_key = (round(wacc_ms["mean"], 6), round(-cer_ms["mean"], 6))
                if cand_key > best_key:
                    best_key = cand_key
                    best_pair = (alpha, lm_w)
        arm_best_params[arm_name] = {"alpha": best_pair[0], "lm_weight": best_pair[1], "val_word_acc": best_key[0], "val_cer": -best_key[1]}

    # Also select paradigm-level optimal (alpha*, lm_weight*) across arms sharing target_mode
    paradigm_best_params = {}
    for tm in ("english_62", "braille_cell_65"):
        arms_in_tm = [a for a, cfg in ALL_Q2_ARMS.items() if cfg["target_mode"] == tm]
        best_key = (-1.0, -float("inf"))
        best_pair = None
        for alpha in ALPHA_GRID:
            for lm_w in LAMBDA_GRID:
                gkey = f"a{alpha}_l{lm_w}"
                mean_wacc = float(np.mean([val_grid[a][gkey]["val_word_acc"]["mean"] for a in arms_in_tm]))
                mean_cer = float(np.mean([val_grid[a][gkey]["val_cer"]["mean"] for a in arms_in_tm]))
                cand_key = (round(mean_wacc, 6), round(-mean_cer, 6))
                if cand_key > best_key:
                    best_key = cand_key
                    best_pair = (alpha, lm_w)
        paradigm_best_params[tm] = {"alpha": best_pair[0], "lm_weight": best_pair[1], "mean_val_word_acc": round(best_key[0], 4), "mean_val_cer": round(-best_key[1], 4)}

    # Evaluate frozen test 99 under: (1) fixed (0.2, 2.0), (2) paradigm_tuned, (3) arm_tuned
    test_evaluations = {}
    for arm_name, cfg in ALL_Q2_ARMS.items():
        tm = cfg["target_mode"]
        settings = {
            "fixed_a0.2_l2.0": (0.2, 2.0),
            "paradigm_val_tuned": (paradigm_best_params[tm]["alpha"], paradigm_best_params[tm]["lm_weight"]),
            "arm_val_tuned": (arm_best_params[arm_name]["alpha"], arm_best_params[arm_name]["lm_weight"]),
        }
        arm_eval = {}
        for s_label, (a_val, l_val) in settings.items():
            per_seed = {}
            for s in SEEDS:
                per_seed[str(s)] = score_split(test_cands_by_arm_seed[arm_name][s], tm, train_lexicon, a_val, l_val, keep_per_sample=True)
            agg = {
                "alpha": a_val,
                "lm_weight": l_val,
                "word_acc": mean_std([per_seed[str(s)]["word_acc"] for s in SEEDS]),
                "iv_acc": mean_std([per_seed[str(s)]["iv_acc"] for s in SEEDS]),
                "oov_acc": mean_std([per_seed[str(s)]["oov_acc"] for s in SEEDS]),
                "cer": mean_std([per_seed[str(s)]["cer"] for s in SEEDS]),
                "per_seed": per_seed,
            }
            if tm == "braille_cell_65":
                agg["bcer"] = mean_std([per_seed[str(s)]["bcer"] for s in SEEDS])
                agg["cell_exact_acc"] = mean_std([per_seed[str(s)]["cell_exact_acc"] for s in SEEDS])
            arm_eval[s_label] = agg
        test_evaluations[arm_name] = arm_eval

    out_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_val_beam_tuning.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "alpha_grid": ALPHA_GRID,
                "lambda_grid": LAMBDA_GRID,
                "paradigm_best_params": paradigm_best_params,
                "arm_best_params": arm_best_params,
                "val_grid": val_grid,
                "test_evaluations": test_evaluations,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 106)
    print("VALIDATION-ONLY BEAM HYPERPARAMETER TUNING SUMMARY (102 VAL -> 99 TEST)")
    print("=" * 106)
    print("Paradigm-level Val-Optimal (alpha*, lm_weight*):", paradigm_best_params)
    print(f"{'Arm':<35} | {'Fixed (0.2, 2.0)':<18} | {'Arm-Tuned (a*, l*)':<24} | {'Paradigm-Tuned':<18}")
    print("-" * 106)
    for arm_name in ALL_Q2_ARMS:
        fx = test_evaluations[arm_name]["fixed_a0.2_l2.0"]["word_acc"]
        at = test_evaluations[arm_name]["arm_val_tuned"]["word_acc"]
        pt = test_evaluations[arm_name]["paradigm_val_tuned"]["word_acc"]
        ap = arm_best_params[arm_name]
        print(
            f"{arm_name:<35} | "
            f"{fx['mean']:5.2f}±{fx['std']:4.2f}%      | "
            f"{at['mean']:5.2f}±{at['std']:4.2f}% ({ap['alpha']},{ap['lm_weight']}) | "
            f"{pt['mean']:5.2f}±{pt['std']:4.2f}%"
        )
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
