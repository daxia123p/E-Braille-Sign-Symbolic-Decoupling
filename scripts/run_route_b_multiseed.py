#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B — Phase 2: 3-Seed Controlled Factorial & Architecture Suite.

5 Arms x 3 Seeds (42, 123, 456) = 15 Runs:
Group A (Pure 2x2 Factorial inside MatchedBaselineCRNN):
  1. stretch_eng62_matched_crnn
  2. aspectpad_eng62_matched_crnn
  3. stretch_cell65_matched_crnn
  4. aspectpad_cell65_matched_crnn
Group B (Controlled Architecture Comparison under AspectPad + Cell65):
  5. aspectpad_cell65_ebraillenet
"""

import os
import sys
import json
import shutil
import argparse
from types import SimpleNamespace
from collections import defaultdict
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from run_route_b_pilot import (
    ARMS,
    run_arm,
    build_train_lexicon,
    exact_mcnemar_binomial_p,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MULTISEED_ARMS = [
    "stretch_eng62_matched_crnn",
    "aspectpad_eng62_matched_crnn",
    "stretch_cell65_matched_crnn",
    "aspectpad_cell65_matched_crnn",
    "aspectpad_cell65_ebraillenet",
]
SEEDS = [42, 123, 456]

PAIRWISE_COMPARISONS = [
    ("aspectpad_eng62_matched_crnn", "stretch_eng62_matched_crnn", "geom_under_eng62"),
    ("stretch_cell65_matched_crnn", "stretch_eng62_matched_crnn", "paradigm_under_stretch"),
    ("aspectpad_cell65_matched_crnn", "stretch_cell65_matched_crnn", "geom_under_cell65"),
    ("aspectpad_cell65_matched_crnn", "aspectpad_eng62_matched_crnn", "paradigm_under_aspectpad"),
    ("aspectpad_cell65_matched_crnn", "stretch_eng62_matched_crnn", "full_route_b_vs_legacy"),
    ("aspectpad_cell65_matched_crnn", "aspectpad_cell65_ebraillenet", "matched_crnn_vs_ebraillenet"),
]


def maybe_reuse_pilot_seed42(arm: str, dst_dir: str):
    dst_eval = os.path.join(dst_dir, "eval_test_99.json")
    if os.path.exists(dst_eval):
        return False
    src_dir = os.path.join(ROOT_DIR, "runs", "route_b_pilot", arm)
    src_eval = os.path.join(src_dir, "eval_test_99.json")
    src_syn = os.path.join(src_dir, "best_syn.pt")
    src_real = os.path.join(src_dir, "best_real.pt")
    if os.path.exists(src_eval) and os.path.exists(src_syn) and os.path.exists(src_real):
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src_syn, os.path.join(dst_dir, "best_syn.pt"))
        shutil.copy2(src_real, os.path.join(dst_dir, "best_real.pt"))
        shutil.copy2(src_eval, dst_eval)
        print(f"[REUSE] Copied verified seed=42 pilot artifacts for {arm} -> {dst_dir}")
        return True
    return False


def mean_std(vals):
    arr = np.array(vals, dtype=float)
    m = float(np.mean(arr))
    s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4), "values": [round(float(x), 4) for x in arr]}


def compute_image_cluster_bootstrap(flag_pairs_list, ref_meta, n_boot=10000, seed=42):
    """
    flag_pairs_list: list of (target_flags, ref_flags) per seed,
    aligned with ref_meta (99 test crops grouped into M=70 raw image clusters).
    """
    rng = np.random.default_rng(seed)
    cluster_indices = defaultdict(list)
    for i, item in enumerate(ref_meta):
        img_id = item["filename"].split("_")[0]
        cluster_indices[img_id].append(i)

    unique_imgs = sorted(cluster_indices.keys())
    n_clusters = len(unique_imgs)
    assert n_clusters == 70, f"Expected 70 unique raw image clusters, got {n_clusters}"

    diffs = np.zeros((len(flag_pairs_list), len(ref_meta)), dtype=float)
    for s_idx, (tgt_f, ref_f) in enumerate(flag_pairs_list):
        for i in range(len(ref_meta)):
            diffs[s_idx, i] = (1.0 if tgt_f[i] else 0.0) - (1.0 if ref_f[i] else 0.0)

    crop_mean_diff = diffs.mean(axis=0)
    c_sums = np.array([crop_mean_diff[cluster_indices[k]].sum() for k in unique_imgs], dtype=float)
    c_lens = np.array([len(cluster_indices[k]) for k in unique_imgs], dtype=float)

    boot_gains = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        boot_gains[b] = (c_sums[idx].sum() / c_lens[idx].sum()) * 100.0

    observed_pp = float(crop_mean_diff.mean() * 100.0)
    return {
        "num_clusters": n_clusters,
        "num_resamples": n_boot,
        "observed_gain_pp": round(observed_pp, 2),
        "bootstrap_mean_pp": round(float(np.mean(boot_gains)), 2),
        "ci_95_percent_pp": [
            round(float(np.percentile(boot_gains, 2.5)), 2),
            round(float(np.percentile(boot_gains, 97.5)), 2),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Route B Phase 2 Multi-Seed Controlled Suite")
    parser.add_argument("--syn-epochs", type=int, default=12)
    parser.add_argument("--real-epochs", type=int, default=60)
    parser.add_argument("--syn-batch-size", type=int, default=64)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--syn-workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    train_lexicon = build_train_lexicon()

    base_out = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed")
    os.makedirs(base_out, exist_ok=True)

    results = {arm: {} for arm in MULTISEED_ARMS}
    for arm in MULTISEED_ARMS:
        for seed in SEEDS:
            run_name = f"{arm}_seed{seed}"
            dst_dir = os.path.join(base_out, run_name)
            if seed == 42 and not args.force:
                maybe_reuse_pilot_seed42(arm, dst_dir)

            run_args = SimpleNamespace(
                syn_epochs=args.syn_epochs,
                real_epochs=args.real_epochs,
                syn_batch_size=args.syn_batch_size,
                real_batch_size=args.real_batch_size,
                syn_workers=args.syn_workers,
                seed=seed,
                out_dir=base_out,
                force=args.force,
            )
            results[arm][seed] = run_arm(run_name, ARMS[arm], run_args, device, train_lexicon)

    # Aggregate 3-seed statistics
    regimes = ("greedy", "beam_no_lex", "beam_train_lex")
    agg_arms = {}
    for arm in MULTISEED_ARMS:
        agg_arms[arm] = {
            "config": ARMS[arm],
            "val_wacc": mean_std([results[arm][s]["best_val_wacc"] for s in SEEDS]),
            "val_cer": mean_std([results[arm][s]["best_val_cer"] for s in SEEDS]),
            "regimes": {},
        }
        for reg in regimes:
            reg_dict = {}
            for key in ("word_acc", "iv_acc", "oov_acc", "cer", "char_acc"):
                reg_dict[key] = mean_std([results[arm][s]["regimes"][reg][key] for s in SEEDS])
            if "bcer" in results[arm][SEEDS[0]]["regimes"][reg]:
                reg_dict["bcer"] = mean_std([results[arm][s]["regimes"][reg]["bcer"] for s in SEEDS])
                reg_dict["cell_exact_acc"] = mean_std([results[arm][s]["regimes"][reg]["cell_exact_acc"] for s in SEEDS])
            reg_dict["length_tiers"] = {}
            for tier in ("short", "medium", "long"):
                reg_dict["length_tiers"][tier] = {
                    "word_acc": mean_std([results[arm][s]["regimes"][reg]["length_tiers"][tier]["word_acc"] for s in SEEDS]),
                    "cer": mean_std([results[arm][s]["regimes"][reg]["length_tiers"][tier]["cer"] for s in SEEDS]),
                }
            agg_arms[arm]["regimes"][reg] = reg_dict

    # Pairwise McNemar tests (per-seed & pooled N=297)
    mcnemar_summary = {}
    for reg in regimes:
        mcnemar_summary[reg] = {}
        for tgt_arm, ref_arm, label in PAIRWISE_COMPARISONS:
            per_seed = {}
            pooled_tgt, pooled_ref = [], []
            for seed in SEEDS:
                f_tgt = [r[f"correct_{reg}"] for r in results[tgt_arm][seed]["per_sample"]]
                f_ref = [r[f"correct_{reg}"] for r in results[ref_arm][seed]["per_sample"]]
                per_seed[str(seed)] = exact_mcnemar_binomial_p(f_tgt, f_ref)
                pooled_tgt.extend(f_tgt)
                pooled_ref.extend(f_ref)
            mcnemar_summary[reg][label] = {
                "target": tgt_arm,
                "reference": ref_arm,
                "per_seed": per_seed,
                "pooled_297": exact_mcnemar_binomial_p(pooled_tgt, pooled_ref),
            }

    # Image-level cluster bootstrap (M=70) for full Route B vs legacy baseline
    cluster_boot = {}
    ref_meta = results["stretch_eng62_matched_crnn"][42]["per_sample"]
    for reg in regimes:
        per_seed_flag_pairs = []
        for seed in SEEDS:
            t_flags = [r[f"correct_{reg}"] for r in results["aspectpad_cell65_matched_crnn"][seed]["per_sample"]]
            r_flags = [r[f"correct_{reg}"] for r in results["stretch_eng62_matched_crnn"][seed]["per_sample"]]
            per_seed_flag_pairs.append((t_flags, r_flags))

        cluster_boot[reg] = {
            "seed42": compute_image_cluster_bootstrap([per_seed_flag_pairs[0]], ref_meta),
            "three_seed_averaged": compute_image_cluster_bootstrap(per_seed_flag_pairs, ref_meta),
        }

    summary = {
        "seeds": SEEDS,
        "arms": agg_arms,
        "mcnemar_tests": mcnemar_summary,
        "image_cluster_bootstrap_m70": cluster_boot,
    }
    sum_path = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 116)
    print("ROUTE B PHASE 2: 3-SEED SUMMARY (MEAN +/- STD across Seeds 42, 123, 456)")
    print("=" * 116)
    print(f"{'Arm':<32} | {'Greedy (%)':<14} | {'TrainLex (%)':<14} | {'IV (%)':<14} | {'OOV (%)':<14} | {'CER':<15}")
    print("-" * 116)
    for arm in MULTISEED_ARMS:
        g = agg_arms[arm]["regimes"]["greedy"]
        tl = agg_arms[arm]["regimes"]["beam_train_lex"]
        print(
            f"{arm:<32} | "
            f"{g['word_acc']['mean']:5.2f}±{g['word_acc']['std']:4.2f}   | "
            f"{tl['word_acc']['mean']:5.2f}±{tl['word_acc']['std']:4.2f}   | "
            f"{tl['iv_acc']['mean']:5.2f}±{tl['iv_acc']['std']:4.2f}   | "
            f"{tl['oov_acc']['mean']:5.2f}±{tl['oov_acc']['std']:4.2f}   | "
            f"{tl['cer']['mean']:.4f}±{tl['cer']['std']:.4f}"
        )
    print(f"\n[SAVED] {sum_path}")


if __name__ == "__main__":
    main()
