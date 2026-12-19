#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B Q2 Step 6: Master Non-Pseudoreplicated Statistical & Forensic Audit Compilation
=======================================================================================

Produces `runs/route_b_q2/q2_master_audit.json` integrating:
  1. 3-Seed Mean +/- SD across all 11 Arms (Greedy, Beam No-Lex, Fixed Train-Lex, Val-Tuned Train-Lex)
  2. Dual OOV Disentanglement: IV (N=48), Real-Train OOV (N=51), Strictly Unseen Syn+Real OOV (N=48), Syn-Seen Real-OOV (N=3)
  3. Rigorous Non-Pseudoreplicated Statistical Inference (NO pooled N=297 primary p-values!):
       - M=70 Image-Level Cluster Bootstrap (10,000 resamples) 95% CI & two-sided p-value
       - M=70 Image-Level Exact Paired Permutation + Wilcoxon Signed-Rank p-values (Accuracy & CER)
       - Per-Seed (42, 123, 456) N=99 Exact McNemar p-values + 3-Seed Majority-Vote N=99 Exact McNemar p-value
       - Holm-Bonferroni step-down correction across primary hypothesis family
  4. Complete 9-Category Error Taxonomy (sum strictly == total_errors, zero omitted 'other')
"""

import os
import sys
import json
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import wilcoxon

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from dataset.braille_cell_dataset import resolve_ctc_split_file
from run_route_b_pilot import exact_mcnemar_binomial_p
from run_route_b_q2_suite import ALL_Q2_ARMS, PHASE2_REUSED_ARMS, SEEDS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TEST_CATEGORIES_9 = [
    "floor_number",
    "facility_sign",
    "room_number",
    "word",
    "phrase",
    "number",
    "restroom_sign",
    "elevator_button",
    "warning_sign",
]

HYPOTHESIS_PAIRS = [
    # Family A: Symbolic Decoupling (Cell-65 vs Eng-62)
    ("aspectpad_cell65_matched_crnn", "aspectpad_eng62_matched_crnn", "decoupling_aspectpad_crnn", True),
    ("stretch_cell65_matched_crnn", "stretch_eng62_matched_crnn", "decoupling_stretch_crnn", True),
    ("aspectpad_cell65_svtr_tiny", "aspectpad_eng62_svtr_tiny", "decoupling_aspectpad_svtr", True),
    ("aspectpad_cell65_vitstr_tiny", "aspectpad_eng62_vitstr_tiny", "decoupling_aspectpad_vitstr", True),
    # Family B: Geometric & Resolution Disentanglement
    ("stretch384_cell65_matched_crnn", "stretch_cell65_matched_crnn", "resolution_stretch128_to_384", True),
    ("aspectpad_cell65_matched_crnn", "stretch384_cell65_matched_crnn", "pure_aspect_at_w384", True),
    ("aspectpad_cell65_matched_crnn", "aspectpad_zero_cell65_matched_crnn", "border_mean_vs_zero_pad", True),
    # Family C: Architecture Comparisons under AspectPad + Cell-65
    ("aspectpad_cell65_matched_crnn", "aspectpad_cell65_ebraillenet", "arch_crnn_vs_ebraillenet", True),
    ("aspectpad_cell65_svtr_tiny", "aspectpad_cell65_matched_crnn", "arch_svtr_vs_crnn", True),
    ("aspectpad_cell65_svtr_tiny", "aspectpad_cell65_vitstr_tiny", "arch_svtr_vs_vitstr", True),
    # Family D: Full Route B vs Legacy Stretch-128 + Eng-62
    ("aspectpad_cell65_matched_crnn", "stretch_eng62_matched_crnn", "full_crnn_vs_legacy", True),
    ("aspectpad_cell65_ebraillenet", "stretch_eng62_matched_crnn", "full_ebraillenet_vs_legacy", True),
    ("aspectpad_cell65_svtr_tiny", "stretch_eng62_matched_crnn", "full_svtr_vs_legacy", True),
]


def load_eval_json(arm_name: str, seed: int):
    if arm_name in PHASE2_REUSED_ARMS:
        p = os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", f"{arm_name}_seed{seed}", "eval_test_99.json")
    else:
        p = os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", f"{arm_name}_seed{seed}", "eval_test_99.json")
    assert os.path.exists(p), f"Missing eval json: {p}"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_syn_vocab_lower():
    lbl_p = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "synthetic", "labels.txt")
    syn_counts = Counter()
    with open(lbl_p, "r", encoding="utf-8") as f:
        for line in f:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 2:
                syn_counts[ps[1].strip().lower()] += 1
    return syn_counts


def load_test_categories():
    test_txt = resolve_ctc_split_file(ROOT_DIR, "test")
    cat_map = {}
    with open(test_txt, "r", encoding="utf-8") as f:
        for line in f:
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 4:
                cat_map[os.path.basename(ps[0])] = ps[3].strip()
    assert len(cat_map) == 99
    assert set(cat_map.values()).issubset(set(TEST_CATEGORIES_9))
    return cat_map


def mean_std(vals):
    arr = np.array(vals, dtype=float)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        "values": [round(float(x), 4) for x in arr],
    }


def holm_bonferroni(p_dict: dict) -> dict:
    keys = list(p_dict.keys())
    m = len(keys)
    sorted_keys = sorted(keys, key=lambda k: p_dict[k])
    adj = {}
    running_max = 0.0
    for i, k in enumerate(sorted_keys):
        val = min(1.0, p_dict[k] * (m - i))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def compute_non_pseudorep_stats(tgt_per_seed_samples: list, ref_per_seed_samples: list, flag_key: str, ed_key: str, n_boot: int = 10000, rng_seed: int = 42):
    """
    tgt_per_seed_samples, ref_per_seed_samples: lists of length 3 (seeds 42, 123, 456), each containing 99 aligned dicts.
    """
    n_seeds = len(SEEDS)
    n_crops = len(tgt_per_seed_samples[0])
    assert n_crops == 99

    cluster_indices = defaultdict(list)
    for i, r in enumerate(ref_per_seed_samples[0]):
        img_id = r["filename"].split("_")[0]
        cluster_indices[img_id].append(i)
    unique_imgs = sorted(cluster_indices.keys())
    assert len(unique_imgs) == 70

    # 1. Per-seed N=99 Exact McNemar + Majority-Vote (>=2/3 seeds) N=99 Exact McNemar
    per_seed_mcnemar = {}
    tgt_mat = np.zeros((n_seeds, n_crops), dtype=float)
    ref_mat = np.zeros((n_seeds, n_crops), dtype=float)
    tgt_ed_mat = np.zeros((n_seeds, n_crops), dtype=float)
    ref_ed_mat = np.zeros((n_seeds, n_crops), dtype=float)
    gt_len_vec = np.array([max(len(r["gt_english"]), 1) for r in ref_per_seed_samples[0]], dtype=float)

    for s_idx, seed in enumerate(SEEDS):
        t_flags = [bool(r[flag_key]) for r in tgt_per_seed_samples[s_idx]]
        r_flags = [bool(r[flag_key]) for r in ref_per_seed_samples[s_idx]]
        per_seed_mcnemar[str(seed)] = exact_mcnemar_binomial_p(t_flags, r_flags)
        tgt_mat[s_idx] = [1.0 if x else 0.0 for x in t_flags]
        ref_mat[s_idx] = [1.0 if x else 0.0 for x in r_flags]
        tgt_ed_mat[s_idx] = [float(r[ed_key]) for r in tgt_per_seed_samples[s_idx]]
        ref_ed_mat[s_idx] = [float(r[ed_key]) for r in ref_per_seed_samples[s_idx]]

    maj_tgt = (tgt_mat.sum(axis=0) >= 2.0).tolist()
    maj_ref = (ref_mat.sum(axis=0) >= 2.0).tolist()
    maj_mcnemar = exact_mcnemar_binomial_p(maj_tgt, maj_ref)

    # 2. M=70 Image-Level Cluster Bootstrap on 3-seed-averaged crop diff
    crop_diff = (tgt_mat - ref_mat).mean(axis=0)  # shape [99]
    c_sums = np.array([crop_diff[cluster_indices[k]].sum() for k in unique_imgs], dtype=float)
    c_lens = np.array([len(cluster_indices[k]) for k in unique_imgs], dtype=float)
    obs_gain_pp = float(crop_diff.mean() * 100.0)

    rng_boot = np.random.default_rng(rng_seed)
    rng_perm = np.random.default_rng(rng_seed + 1000)
    boot_gains = np.empty(n_boot, dtype=float)
    perm_gains = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng_boot.integers(0, 70, size=70)
        boot_gains[b] = (c_sums[idx].sum() / c_lens[idx].sum()) * 100.0
        signs = rng_perm.choice([-1.0, 1.0], size=70)
        perm_gains[b] = ((c_sums * signs).sum() / c_lens.sum()) * 100.0

    zero_crossings = int(min(np.sum(boot_gains <= 0.0), np.sum(boot_gains >= 0.0)))
    p_boot = max(1.0 / n_boot, min(1.0, 2.0 * zero_crossings / float(n_boot)))
    p_perm_acc = float(np.mean(np.abs(perm_gains) >= abs(obs_gain_pp) - 1e-12))

    # 3. M=70 Image-Level Paired Wilcoxon Signed-Rank (Accuracy & CER)
    img_acc_diff = c_sums / c_lens  # per-image mean accuracy diff across 3 seeds & crops
    if np.allclose(img_acc_diff, 0.0):
        p_wilcoxon_acc = 1.0
    else:
        p_wilcoxon_acc = float(wilcoxon(img_acc_diff, zero_method="wilcox", alternative="two-sided").pvalue)

    crop_cer_diff = (tgt_ed_mat - ref_ed_mat).mean(axis=0) / gt_len_vec
    img_cer_diff = np.array([crop_cer_diff[cluster_indices[k]].mean() for k in unique_imgs], dtype=float)
    if np.allclose(img_cer_diff, 0.0):
        p_wilcoxon_cer = 1.0
    else:
        p_wilcoxon_cer = float(wilcoxon(img_cer_diff, zero_method="wilcox", alternative="two-sided").pvalue)

    return {
        "m70_cluster_bootstrap": {
            "num_clusters": 70,
            "num_resamples": n_boot,
            "zero_crossings": zero_crossings,
            "observed_gain_pp": round(obs_gain_pp, 2),
            "ci_95_pp": [round(float(np.percentile(boot_gains, 2.5)), 2), round(float(np.percentile(boot_gains, 97.5)), 2)],
            "two_sided_p": float(p_boot),
        },
        "m70_image_paired_permutation_acc_p": float(p_perm_acc),
        "m70_image_wilcoxon_acc_p": float(p_wilcoxon_acc),
        "m70_image_wilcoxon_cer_p": float(p_wilcoxon_cer),
        "n99_per_seed_mcnemar": per_seed_mcnemar,
        "n99_majority_vote_mcnemar": maj_mcnemar,
    }


def main():
    syn_counts = load_syn_vocab_lower()
    cat_map = load_test_categories()

    tune_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_val_beam_tuning.json")
    assert os.path.exists(tune_path), f"Missing {tune_path}; run tune_beam_on_val_q2.py first!"
    with open(tune_path, "r", encoding="utf-8") as f:
        tune_data = json.load(f)

    e2e_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_e2e_rigorous.json")
    if os.path.exists(e2e_path):
        with open(e2e_path, "r", encoding="utf-8") as f:
            e2e_data = json.load(f)
    else:
        e2e_data = None

    prof_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_arch_profile.json")
    if os.path.exists(prof_path):
        with open(prof_path, "r", encoding="utf-8") as f:
            prof_data = json.load(f)
    else:
        prof_data = None

    raw_evals = {arm: [load_eval_json(arm, s) for s in SEEDS] for arm in ALL_Q2_ARMS}

    # Verify Syn+Real OOV split counts on test_99
    sample0 = raw_evals["aspectpad_cell65_matched_crnn"][0]["per_sample"]
    n_iv = sum(1 for r in sample0 if r["is_iv"])
    n_real_oov = sum(1 for r in sample0 if not r["is_iv"])
    n_strict_oov = sum(1 for r in sample0 if not r["is_iv"] and syn_counts[r["gt_english"].lower()] == 0)
    n_syn_seen_oov = sum(1 for r in sample0 if not r["is_iv"] and syn_counts[r["gt_english"].lower()] > 0)
    assert (n_iv, n_real_oov, n_strict_oov, n_syn_seen_oov) == (48, 51, 48, 3), (n_iv, n_real_oov, n_strict_oov, n_syn_seen_oov)

    # 1. Summarize all 11 arms across Greedy, Beam No-Lex, Fixed Train-Lex, and Val-Tuned Train-Lex
    arm_summaries = {}
    for arm_name, cfg in ALL_Q2_ARMS.items():
        tm = cfg["target_mode"]
        evals = raw_evals[arm_name]
        arm_dict = {
            "config": cfg,
            "val_wacc": mean_std([e["best_val_wacc"] for e in evals]),
            "val_cer": mean_std([e["best_val_cer"] for e in evals]),
            "regimes": {},
        }

        for rname in ("greedy", "beam_no_lex", "beam_train_lex"):
            reg = {}
            for key in ("word_acc", "iv_acc", "oov_acc", "cer", "char_acc"):
                reg[key] = mean_std([e["regimes"][rname][key] for e in evals])
            if tm == "braille_cell_65":
                reg["bcer"] = mean_std([e["regimes"][rname]["bcer"] for e in evals])
                reg["cell_exact_acc"] = mean_std([e["regimes"][rname]["cell_exact_acc"] for e in evals])

            # Dual OOV disentanglement (N=48 strictly unseen in Syn+Real vs N=3 Syn-seen)
            strict_accs, syn_seen_accs = [], []
            for e in evals:
                s_ok = [r[f"correct_{rname}"] for r in e["per_sample"] if not r["is_iv"] and syn_counts[r["gt_english"].lower()] == 0]
                y_ok = [r[f"correct_{rname}"] for r in e["per_sample"] if not r["is_iv"] and syn_counts[r["gt_english"].lower()] > 0]
                strict_accs.append(sum(s_ok) / len(s_ok) * 100.0)
                syn_seen_accs.append(sum(y_ok) / len(y_ok) * 100.0)
            reg["strict_unseen_oov_acc_n48"] = mean_std(strict_accs)
            reg["syn_seen_real_oov_acc_n3"] = mean_std(syn_seen_accs)

            reg["length_tiers"] = {}
            for tier in ("short", "medium", "long"):
                reg["length_tiers"][tier] = {
                    "word_acc": mean_std([e["regimes"][rname]["length_tiers"][tier]["word_acc"] for e in evals]),
                    "cer": mean_std([e["regimes"][rname]["length_tiers"][tier]["cer"] for e in evals]),
                }
            arm_dict["regimes"][rname] = reg

        # Include Val-Tuned Train-Lex (both paradigm_val_tuned & arm_val_tuned)
        for tkey in ("paradigm_val_tuned", "arm_val_tuned"):
            te = tune_data["test_evaluations"][arm_name][tkey]
            reg_t = {
                "alpha": te["alpha"],
                "lm_weight": te["lm_weight"],
                "word_acc": te["word_acc"],
                "iv_acc": te["iv_acc"],
                "oov_acc": te["oov_acc"],
                "cer": te["cer"],
            }
            if tm == "braille_cell_65":
                reg_t["bcer"] = te["bcer"]
                reg_t["cell_exact_acc"] = te["cell_exact_acc"]
            strict_accs, syn_seen_accs = [], []
            for s in SEEDS:
                ps = te["per_seed"][str(s)]["per_sample"]
                s_ok = [r["correct"] for r in ps if not r["is_iv"] and syn_counts[r["gt_english"].lower()] == 0]
                y_ok = [r["correct"] for r in ps if not r["is_iv"] and syn_counts[r["gt_english"].lower()] > 0]
                strict_accs.append(sum(s_ok) / len(s_ok) * 100.0)
                syn_seen_accs.append(sum(y_ok) / len(y_ok) * 100.0)
            reg_t["strict_unseen_oov_acc_n48"] = mean_std(strict_accs)
            reg_t["syn_seen_real_oov_acc_n3"] = mean_std(syn_seen_accs)
            arm_dict["regimes"][tkey] = reg_t

        arm_summaries[arm_name] = arm_dict

    # 2. Non-Pseudoreplicated Hypothesis Tests + Holm-Bonferroni Correction
    hypothesis_tests = {}
    for reg_key, flag_name, ed_name, src_type in [
        ("greedy", "correct_greedy", "ed_greedy", "raw"),
        ("beam_train_lex", "correct_beam_train_lex", "ed_beam_train_lex", "raw"),
        ("arm_val_tuned", "correct", "ed", "tuned"),
    ]:
        tests_reg = {}
        primary_p_boot, primary_p_wilc, primary_p_maj = {}, {}, {}
        for tgt_arm, ref_arm, label, is_primary in HYPOTHESIS_PAIRS:
            if src_type == "raw":
                tgt_s = [e["per_sample"] for e in raw_evals[tgt_arm]]
                ref_s = [e["per_sample"] for e in raw_evals[ref_arm]]
            else:
                tgt_s = [tune_data["test_evaluations"][tgt_arm]["arm_val_tuned"]["per_seed"][str(s)]["per_sample"] for s in SEEDS]
                ref_s = [tune_data["test_evaluations"][ref_arm]["arm_val_tuned"]["per_seed"][str(s)]["per_sample"] for s in SEEDS]

            st = compute_non_pseudorep_stats(tgt_s, ref_s, flag_name, ed_name)
            st["target"] = tgt_arm
            st["reference"] = ref_arm
            st["is_primary"] = is_primary
            tests_reg[label] = st
            if is_primary:
                primary_p_boot[label] = st["m70_cluster_bootstrap"]["two_sided_p"]
                primary_p_wilc[label] = st["m70_image_wilcoxon_acc_p"]
                primary_p_maj[label] = st["n99_majority_vote_mcnemar"]["p_value"]

        holm_boot = holm_bonferroni(primary_p_boot)
        holm_wilc = holm_bonferroni(primary_p_wilc)
        holm_maj = holm_bonferroni(primary_p_maj)
        for label in tests_reg:
            if label in holm_boot:
                tests_reg[label]["holm_bonferroni"] = {
                    "cluster_boot_p_adj": holm_boot[label],
                    "wilcoxon_acc_p_adj": holm_wilc[label],
                    "majority_mcnemar_p_adj": holm_maj[label],
                }
        hypothesis_tests[reg_key] = tests_reg

    # 3. Complete 9-Category Error Taxonomy (zero omitted 'other')
    error_taxonomy = {}
    for arm_name in ("aspectpad_cell65_matched_crnn", "aspectpad_cell65_ebraillenet", "aspectpad_cell65_svtr_tiny"):
        evals = raw_evals[arm_name]
        total_trials = 0
        total_correct = 0
        total_errors = 0
        ed1, ed2, ed3p = 0, 0, 0
        iv_err, oov_err, strict_oov_err = 0, 0, 0
        cell_exact_but_eng_fail = 0
        cat_counts = {c: 0 for c in TEST_CATEGORIES_9}

        for e in evals:
            for r in e["per_sample"]:
                total_trials += 1
                if r["correct_beam_train_lex"]:
                    total_correct += 1
                    continue
                total_errors += 1
                ed = r["ed_beam_train_lex"]
                if ed == 1:
                    ed1 += 1
                elif ed == 2:
                    ed2 += 1
                else:
                    ed3p += 1
                if r["is_iv"]:
                    iv_err += 1
                else:
                    oov_err += 1
                    if syn_counts[r["gt_english"].lower()] == 0:
                        strict_oov_err += 1
                if r.get("cell_exact_beam_train_lex", False):
                    cell_exact_but_eng_fail += 1
                cat = cat_map[r["filename"]]
                cat_counts[cat] += 1

        assert sum(cat_counts.values()) == total_errors, f"Category sum mismatch for {arm_name}: {sum(cat_counts.values())} != {total_errors}"
        error_taxonomy[arm_name] = {
            "total_trials": total_trials,
            "total_correct": total_correct,
            "total_errors": total_errors,
            "ed_breakdown": {"ed1": ed1, "ed2": ed2, "ed3_plus": ed3p},
            "iv_errors": iv_err,
            "real_oov_errors": oov_err,
            "strict_unseen_oov_errors": strict_oov_err,
            "cell_exact_but_eng_fail": cell_exact_but_eng_fail,
            "all_9_category_errors": cat_counts,
        }

    master = {
        "split_counts": {
            "train_real": 298,
            "val_real": 102,
            "test_real": 99,
            "iv_test_n": n_iv,
            "real_train_oov_test_n": n_real_oov,
            "strictly_unseen_syn_real_oov_test_n": n_strict_oov,
            "syn_seen_real_oov_test_n": n_syn_seen_oov,
            "unique_test_raw_images_m": 70,
        },
        "arch_profile": prof_data,
        "arms": arm_summaries,
        "hypothesis_tests_non_pseudorep": hypothesis_tests,
        "error_taxonomy_complete_9cat": error_taxonomy,
        "e2e_rigorous_summary": {
            "detector_test70": e2e_data["detector_test70"] if e2e_data else None,
            "val_oof_padding_selection": e2e_data["val_oof_padding_selection"] if e2e_data else None,
            "test70_unbiased_at_val_r_star": e2e_data["test70_unbiased_at_val_r_star"] if e2e_data else None,
            "e2e_latency_on_70_images": e2e_data["e2e_latency_on_70_images"] if e2e_data else None,
        } if e2e_data else None,
    }

    out_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_master_audit.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 118)
    print("Q2 MASTER 11-ARM BENCHMARK SUMMARY (3-SEED MEAN ± STD, 99 TEST CROPS)")
    print("=" * 118)
    print(f"{'Arm':<35} | {'Greedy':<12} | {'FixedTL(0.2,2)':<14} | {'ValTunedTL':<14} | {'RealOOV(51)':<12} | {'StrictOOV(48)':<13} | {'CER(FixedTL)':<13}")
    print("-" * 118)
    for arm_name in ALL_Q2_ARMS:
        r_g = arm_summaries[arm_name]["regimes"]["greedy"]
        r_fx = arm_summaries[arm_name]["regimes"]["beam_train_lex"]
        r_vt = arm_summaries[arm_name]["regimes"]["arm_val_tuned"]
        print(
            f"{arm_name:<35} | "
            f"{r_g['word_acc']['mean']:5.2f}±{r_g['word_acc']['std']:4.2f} | "
            f"{r_fx['word_acc']['mean']:5.2f}±{r_fx['word_acc']['std']:4.2f}   | "
            f"{r_vt['word_acc']['mean']:5.2f}±{r_vt['word_acc']['std']:4.2f}   | "
            f"{r_fx['oov_acc']['mean']:5.2f}±{r_fx['oov_acc']['std']:4.2f} | "
            f"{r_fx['strict_unseen_oov_acc_n48']['mean']:5.2f}±{r_fx['strict_unseen_oov_acc_n48']['std']:4.2f}  | "
            f"{r_fx['cer']['mean']:.4f}±{r_fx['cer']['std']:.4f}"
        )

    print("\n" + "=" * 118)
    print("KEY NON-PSEUDOREPLICATED HYPOTHESIS TESTS (FIXED BEAM_TRAIN_LEX, M=70 IMAGES & N=99 MAJORITY-VOTE)")
    print("=" * 118)
    for label, st in hypothesis_tests["beam_train_lex"].items():
        cb = st["m70_cluster_bootstrap"]
        hb = st.get("holm_bonferroni", {})
        print(
            f"{label:<30} | Gain={cb['observed_gain_pp']:+6.2f}pp (95%CI [{cb['ci_95_pp'][0]:+5.2f}, {cb['ci_95_pp'][1]:+5.2f}]) | "
            f"Boot_p={cb['two_sided_p']:.4g} (Holm={hb.get('cluster_boot_p_adj', 1.0):.4g}) | "
            f"Wilc_p={st['m70_image_wilcoxon_acc_p']:.4g} | MajMcN_p={st['n99_majority_vote_mcnemar']['p_value']:.4g}"
        )
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
