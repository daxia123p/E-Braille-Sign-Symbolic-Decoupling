#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B — Phase 1: Controlled 2x2 Paradigm Validation Pilot (+ Matched BaselineCRNN)

Arms (Seed = 42, identical training budget & optimizer):
1. stretch_eng62_ebraillenet   : Stretch (32x128) + Direct English 62-class CTC + EBrailleNet
2. aspectpad_eng62_ebraillenet : AspectPad (32x384) + Direct English 62-class CTC + EBrailleNet
3. stretch_cell65_ebraillenet  : Stretch (32x128) + 65-class Braille Cell CTC + UEB-2024 + EBrailleNet
4. aspectpad_cell65_ebraillenet: AspectPad (32x384) + 65-class Braille Cell CTC + UEB-2024 + EBrailleNet
5. aspectpad_cell65_matched_crnn: AspectPad (32x384) + 65-class Braille Cell CTC + UEB-2024 + MatchedBaselineCRNN
"""

import os
import sys
import json
import time
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from models.recognizer import build_sequence_recognizer
from dataset.braille_cell_dataset import (
    BrailleCropBenchmarkDataset,
    collate_fn_route_b,
    load_vocab62,
    resolve_ctc_split_file,
)
from utils.decoder import (
    levenshtein,
    ctc_greedy_decode_batch,
    ctc_prefix_beam_search_single,
)
from utils.ueb_translator import (
    IDX2CELL,
    NUM_CELL_CLASSES,
    braille_cells_to_english,
    clean_braille_cells,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


ARMS = {
    "stretch_eng62_ebraillenet": {
        "geom_mode": "stretch",
        "target_mode": "english_62",
        "arch": "ebraillenet",
    },
    "aspectpad_eng62_ebraillenet": {
        "geom_mode": "aspect_pad",
        "target_mode": "english_62",
        "arch": "ebraillenet",
    },
    "stretch_cell65_ebraillenet": {
        "geom_mode": "stretch",
        "target_mode": "braille_cell_65",
        "arch": "ebraillenet",
    },
    "aspectpad_cell65_ebraillenet": {
        "geom_mode": "aspect_pad",
        "target_mode": "braille_cell_65",
        "arch": "ebraillenet",
    },
    "aspectpad_cell65_matched_crnn": {
        "geom_mode": "aspect_pad",
        "target_mode": "braille_cell_65",
        "arch": "matched_crnn",
    },
    "stretch_eng62_matched_crnn": {
        "geom_mode": "stretch",
        "target_mode": "english_62",
        "arch": "matched_crnn",
    },
    "aspectpad_eng62_matched_crnn": {
        "geom_mode": "aspect_pad",
        "target_mode": "english_62",
        "arch": "matched_crnn",
    },
    "stretch_cell65_matched_crnn": {
        "geom_mode": "stretch",
        "target_mode": "braille_cell_65",
        "arch": "matched_crnn",
    },
}


def set_seed(seed: int = 42):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_model(arch: str, num_classes: int):
    return build_sequence_recognizer(arch, num_classes=num_classes)


def get_idx2tok(target_mode: str):
    if target_mode == "braille_cell_65":
        return IDX2CELL, NUM_CELL_CLASSES
    _, i2c = load_vocab62(ROOT_DIR)
    return i2c, 62


def evaluate_val_greedy(model, loader, device, target_mode: str, idx2tok: dict, criterion: nn.CTCLoss):
    model.eval()
    val_loss_sum = 0.0
    total_samples = 0
    correct_ci = 0
    total_edits = 0
    total_chars = 0

    with torch.no_grad():
        for imgs, targets_concat, target_lengths, target_strs, eng_gts, braille_gts, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets_concat = targets_concat.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            b_size = imgs.size(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(imgs)

            t_len = logits.size(0)
            input_lengths = torch.full((b_size,), t_len, dtype=torch.long, device=device)
            loss = criterion(logits.float().log_softmax(2), targets_concat, input_lengths, target_lengths)
            val_loss_sum += float(loss.item()) * b_size
            total_samples += b_size

            raw_preds = ctc_greedy_decode_batch(logits.float(), idx2tok)
            for raw_p, eng_gt in zip(raw_preds, eng_gts):
                eng_p = braille_cells_to_english(raw_p) if target_mode == "braille_cell_65" else raw_p
                if eng_p.lower() == eng_gt.lower():
                    correct_ci += 1
                total_edits += levenshtein(eng_p.lower(), eng_gt.lower())
                total_chars += len(eng_gt)

    avg_loss = val_loss_sum / max(total_samples, 1)
    word_acc = correct_ci / max(total_samples, 1) * 100.0
    cer = total_edits / max(total_chars, 1)
    return avg_loss, word_acc, cer


def exact_mcnemar_binomial_p(flags_a, flags_b):
    n10 = sum(1 for a, b in zip(flags_a, flags_b) if a and not b)
    n01 = sum(1 for a, b in zip(flags_a, flags_b) if not a and b)
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": n10, "n01": n01, "p_value": 1.0}
    k = min(n10, n01)
    if k < n_disc - k:
        tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    else:
        p_val = 1.0
    return {"n10": n10, "n01": n01, "p_value": float(p_val)}


def build_train_lexicon():
    split_txt = resolve_ctc_split_file(ROOT_DIR, "train")
    lex = set()
    with open(split_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            eng = parts[1].strip().lower()
            if eng:
                lex.add(eng)
    return lex


def run_arm(arm_name: str, cfg: dict, args, device: torch.device, train_lexicon: set):
    if args.syn_epochs < 1 or args.real_epochs < 1:
        raise ValueError("syn_epochs and real_epochs must be >= 1")
    arm_dir = os.path.join(args.out_dir, arm_name)
    eval_json_path = os.path.join(arm_dir, "eval_test_99.json")
    if os.path.exists(eval_json_path) and not args.force:
        print(f"[SKIP] {arm_name}: {eval_json_path} already exists.")
        with open(eval_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(arm_dir, exist_ok=True)
    set_seed(args.seed)

    geom_mode = cfg["geom_mode"]
    target_mode = cfg["target_mode"]
    arch = cfg["arch"]
    idx2tok, num_classes = get_idx2tok(target_mode)

    print("\n" + "=" * 80)
    print(f"[ARM] {arm_name} | geom={geom_mode} | target={target_mode} ({num_classes} cls) | arch={arch}")
    print("=" * 80)

    # Datasets
    syn_train_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "train", geom_mode, target_mode, is_train=False)
    syn_val_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "val", geom_mode, target_mode, is_train=False)
    real_train_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "train", geom_mode, target_mode, is_train=True)
    real_val_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "val", geom_mode, target_mode, is_train=False)
    real_test_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "test", geom_mode, target_mode, is_train=False)

    g_syn = torch.Generator()
    g_syn.manual_seed(args.seed)
    syn_train_loader = DataLoader(
        syn_train_ds,
        batch_size=args.syn_batch_size,
        shuffle=True,
        num_workers=args.syn_workers,
        collate_fn=collate_fn_route_b,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.syn_workers > 0),
        worker_init_fn=seed_worker,
        generator=g_syn,
    )
    syn_val_loader = DataLoader(
        syn_val_ds,
        batch_size=args.syn_batch_size,
        shuffle=False,
        num_workers=args.syn_workers,
        collate_fn=collate_fn_route_b,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.syn_workers > 0),
        worker_init_fn=seed_worker,
    )

    g_real = torch.Generator()
    g_real.manual_seed(args.seed)
    real_train_loader = DataLoader(
        real_train_ds,
        batch_size=args.real_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn_route_b,
        worker_init_fn=seed_worker,
        generator=g_real,
    )
    real_val_loader = DataLoader(
        real_val_ds,
        batch_size=args.real_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_route_b,
    )
    real_test_loader = DataLoader(
        real_test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_route_b,
    )

    model = build_model(arch, num_classes).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    # ------------------------------------------------------------------
    # Stage 1: Synthetic Pretraining
    # ------------------------------------------------------------------
    best_syn_path = os.path.join(arm_dir, "best_syn.pt")
    syn_history = []
    if os.path.exists(best_syn_path) and not args.force:
        print(f"  [Stage 1] Found existing {best_syn_path}, skipping synthetic pretraining.")
    else:
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.syn_epochs, 1), eta_min=1e-5)
        best_syn_loss = float("inf")

        for ep in range(1, args.syn_epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss_sum = 0.0
            tr_cnt = 0
            for imgs, targets_concat, target_lengths, _, _, _, _ in syn_train_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets_concat = targets_concat.to(device, non_blocking=True)
                target_lengths = target_lengths.to(device, non_blocking=True)
                b_size = imgs.size(0)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(imgs)
                t_len = logits.size(0)
                input_lengths = torch.full((b_size,), t_len, dtype=torch.long, device=device)
                loss = criterion(logits.float().log_softmax(2), targets_concat, input_lengths, target_lengths)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                tr_loss_sum += float(loss.item()) * b_size
                tr_cnt += b_size

            scheduler.step()
            tr_loss = tr_loss_sum / max(tr_cnt, 1)
            va_loss, va_wacc, va_cer = evaluate_val_greedy(model, syn_val_loader, device, target_mode, idx2tok, criterion)
            dt = time.time() - t0
            print(f"  [Syn Ep {ep:02d}/{args.syn_epochs:02d}] tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_greedy_acc={va_wacc:.2f}% | {dt:.1f}s")
            syn_history.append({"epoch": ep, "tr_loss": round(tr_loss, 5), "va_loss": round(va_loss, 5), "va_greedy_acc": round(va_wacc, 2), "sec": round(dt, 2)})

            if va_loss < best_syn_loss:
                best_syn_loss = va_loss
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "va_loss": va_loss, "va_greedy_acc": va_wacc}, best_syn_path)

    # ------------------------------------------------------------------
    # Stage 2: Real Physical Fine-Tuning (select strictly on 102 val crops)
    # ------------------------------------------------------------------
    ckpt_syn = torch.load(best_syn_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_syn["model_state_dict"], strict=True)

    best_real_path = os.path.join(arm_dir, "best_real.pt")
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.real_epochs, 1), eta_min=1e-5)

    best_val_key = (-1.0, -1.0, -float("inf"))  # (val_wacc, -val_cer, -val_loss)
    real_history = []

    for ep in range(1, args.real_epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        tr_cnt = 0
        for imgs, targets_concat, target_lengths, _, _, _, _ in real_train_loader:
            imgs = imgs.to(device)
            targets_concat = targets_concat.to(device)
            target_lengths = target_lengths.to(device)
            b_size = imgs.size(0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(imgs)
            t_len = logits.size(0)
            input_lengths = torch.full((b_size,), t_len, dtype=torch.long, device=device)
            loss = criterion(logits.float().log_softmax(2), targets_concat, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * b_size
            tr_cnt += b_size

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_cnt, 1)
        va_loss, va_wacc, va_cer = evaluate_val_greedy(model, real_val_loader, device, target_mode, idx2tok, criterion)
        dt = time.time() - t0
        cur_key = (round(va_wacc, 6), round(-va_cer, 6), round(-va_loss, 6))
        marker = ""
        if cur_key > best_val_key:
            best_val_key = cur_key
            torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "va_loss": va_loss, "va_wacc": va_wacc, "va_cer": va_cer}, best_real_path)
            marker = " *"
        if ep == 1 or ep % 10 == 0 or ep == args.real_epochs or marker:
            print(f"  [Real Ep {ep:02d}/{args.real_epochs:02d}] tr_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_acc={va_wacc:.2f}% | val_cer={va_cer:.4f}{marker}")
        real_history.append({"epoch": ep, "tr_loss": round(tr_loss, 5), "va_loss": round(va_loss, 5), "va_acc": round(va_wacc, 2), "va_cer": round(va_cer, 4)})

    # ------------------------------------------------------------------
    # Stage 3: Frozen Evaluation on 99 Test Crops (batch_size=1)
    # ------------------------------------------------------------------
    ckpt_best = torch.load(best_real_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_best["model_state_dict"], strict=True)
    model.eval()

    regimes = [
        ("greedy", {"type": "greedy"}),
        ("beam_no_lex", {"type": "beam", "lexicon": None, "beam_width": 20, "lm_weight": 0.0, "length_penalty": 0.0}),
        ("beam_train_lex", {"type": "beam", "lexicon": train_lexicon, "beam_width": 40, "lm_weight": 2.0, "length_penalty": 0.2}),
    ]

    per_sample_records = []
    with torch.no_grad():
        for idx_s, (img_t, _, _, _, eng_gts, braille_gts, fnames) in enumerate(real_test_loader):
            img_t = img_t.to(device)
            logits = model(img_t).float()
            eng_gt = eng_gts[0]
            braille_gt = clean_braille_cells(braille_gts[0])
            fname = fnames[0]
            is_iv = eng_gt.lower() in train_lexicon
            gt_len = len(eng_gt)
            tier = "short" if gt_len <= 3 else ("medium" if gt_len <= 6 else "long")

            rec = {
                "sample_id": idx_s,
                "filename": fname,
                "gt_english": eng_gt,
                "gt_braille": braille_gt,
                "is_iv": is_iv,
                "length_tier": tier,
            }

            raw_greedy = ctc_greedy_decode_batch(logits, idx2tok)[0]
            eng_greedy = braille_cells_to_english(raw_greedy) if target_mode == "braille_cell_65" else raw_greedy

            eng_bnl, raw_bnl = ctc_prefix_beam_search_single(logits, idx2tok, target_mode, lexicon=None, beam_width=20, lm_weight=0.0, length_penalty=0.0)
            eng_btl, raw_btl = ctc_prefix_beam_search_single(logits, idx2tok, target_mode, lexicon=train_lexicon, beam_width=40, lm_weight=2.0, length_penalty=0.2)

            for rname, eng_p, raw_p in [
                ("greedy", eng_greedy, raw_greedy),
                ("beam_no_lex", eng_bnl, raw_bnl),
                ("beam_train_lex", eng_btl, raw_btl),
            ]:
                rec[f"pred_{rname}"] = eng_p
                rec[f"raw_{rname}"] = raw_p
                rec[f"correct_{rname}"] = (eng_p.lower() == eng_gt.lower())
                rec[f"ed_{rname}"] = levenshtein(eng_p.lower(), eng_gt.lower())
                if target_mode == "braille_cell_65":
                    cleaned_raw = clean_braille_cells(raw_p)
                    rec[f"cell_exact_{rname}"] = (cleaned_raw == braille_gt)
                    rec[f"cell_ed_{rname}"] = levenshtein(cleaned_raw, braille_gt)

            per_sample_records.append(rec)

    summary_regimes = {}
    total_gt_chars = sum(len(r["gt_english"]) for r in per_sample_records)
    total_gt_cells = sum(len(r["gt_braille"]) for r in per_sample_records)
    n_iv = sum(1 for r in per_sample_records if r["is_iv"])
    n_oov = sum(1 for r in per_sample_records if not r["is_iv"])

    for rname, _ in regimes:
        n_total = len(per_sample_records)
        correct_all = sum(1 for r in per_sample_records if r[f"correct_{rname}"])
        edits_all = sum(r[f"ed_{rname}"] for r in per_sample_records)
        iv_ok = sum(1 for r in per_sample_records if r["is_iv"] and r[f"correct_{rname}"])
        oov_ok = sum(1 for r in per_sample_records if not r["is_iv"] and r[f"correct_{rname}"])
        cer = edits_all / max(total_gt_chars, 1)

        tiers = {}
        for tname in ("short", "medium", "long"):
            sub = [r for r in per_sample_records if r["length_tier"] == tname]
            t_ok = sum(1 for r in sub if r[f"correct_{rname}"])
            t_ed = sum(r[f"ed_{rname}"] for r in sub)
            t_ch = sum(len(r["gt_english"]) for r in sub)
            tiers[tname] = {
                "n": len(sub),
                "correct": t_ok,
                "word_acc": round(t_ok / max(len(sub), 1) * 100.0, 2),
                "cer": round(t_ed / max(t_ch, 1), 4),
            }

        reg_summary = {
            "correct": correct_all,
            "total": n_total,
            "word_acc": round(correct_all / max(n_total, 1) * 100.0, 2),
            "cer": round(cer, 4),
            "char_acc": round((1.0 - cer) * 100.0, 2),
            "total_edits": edits_all,
            "iv_correct": iv_ok,
            "iv_total": n_iv,
            "iv_acc": round(iv_ok / max(n_iv, 1) * 100.0, 2),
            "oov_correct": oov_ok,
            "oov_total": n_oov,
            "oov_acc": round(oov_ok / max(n_oov, 1) * 100.0, 2),
            "length_tiers": tiers,
        }
        if target_mode == "braille_cell_65":
            cell_ok = sum(1 for r in per_sample_records if r[f"cell_exact_{rname}"])
            cell_ed = sum(r[f"cell_ed_{rname}"] for r in per_sample_records)
            reg_summary["cell_exact_count"] = cell_ok
            reg_summary["cell_exact_acc"] = round(cell_ok / max(n_total, 1) * 100.0, 2)
            reg_summary["bcer"] = round(cell_ed / max(total_gt_cells, 1), 4)

        summary_regimes[rname] = reg_summary

    result = {
        "arm_name": arm_name,
        "config": cfg,
        "num_classes": num_classes,
        "best_real_epoch": int(ckpt_best["epoch"]),
        "best_val_wacc": round(float(ckpt_best["va_wacc"]), 2),
        "best_val_cer": round(float(ckpt_best["va_cer"]), 4),
        "total_gt_chars": total_gt_chars,
        "total_gt_cells": total_gt_cells,
        "regimes": summary_regimes,
        "per_sample": per_sample_records,
        "syn_history": syn_history,
        "real_history": real_history,
    }

    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(
        f"  [TEST 99] {arm_name} | BestValEp={result['best_real_epoch']} (Val={result['best_val_wacc']:.2f}%) | "
        f"Greedy={summary_regimes['greedy']['word_acc']:.2f}% (OOV={summary_regimes['greedy']['oov_acc']:.2f}%) | "
        f"BeamNoLex={summary_regimes['beam_no_lex']['word_acc']:.2f}% | "
        f"TrainLex={summary_regimes['beam_train_lex']['word_acc']:.2f}% (IV={summary_regimes['beam_train_lex']['iv_acc']:.2f}%, OOV={summary_regimes['beam_train_lex']['oov_acc']:.2f}%, CER={summary_regimes['beam_train_lex']['cer']:.4f})"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description="Route B Phase 1 Controlled 2x2 Pilot")
    parser.add_argument("--syn-epochs", type=int, default=12)
    parser.add_argument("--real-epochs", type=int, default=60)
    parser.add_argument("--syn-batch-size", type=int, default=64)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--syn-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT_DIR, "runs", "route_b_pilot"))
    parser.add_argument("--arms", nargs="+", default=list(ARMS.keys()), choices=list(ARMS.keys()))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    train_lexicon = build_train_lexicon()
    print(f"Train-only lexicon size: {len(train_lexicon)} unique lowercase words")

    os.makedirs(args.out_dir, exist_ok=True)
    all_results = {}
    for arm_name in args.arms:
        all_results[arm_name] = run_arm(arm_name, ARMS[arm_name], args, device, train_lexicon)

    # Pairwise McNemar tests
    mcnemar_matrix = {}
    ref_arm = "stretch_eng62_ebraillenet"
    for regime in ("greedy", "beam_no_lex", "beam_train_lex"):
        mcnemar_matrix[regime] = {}
        if ref_arm in all_results:
            ref_flags = [r[f"correct_{regime}"] for r in all_results[ref_arm]["per_sample"]]
            for arm_name, res in all_results.items():
                if arm_name == ref_arm:
                    continue
                tgt_flags = [r[f"correct_{regime}"] for r in res["per_sample"]]
                mcnemar_matrix[regime][f"{arm_name}_vs_{ref_arm}"] = exact_mcnemar_binomial_p(tgt_flags, ref_flags)

        if "aspectpad_cell65_ebraillenet" in all_results and "aspectpad_cell65_matched_crnn" in all_results:
            f4 = [r[f"correct_{regime}"] for r in all_results["aspectpad_cell65_ebraillenet"]["per_sample"]]
            f5 = [r[f"correct_{regime}"] for r in all_results["aspectpad_cell65_matched_crnn"]["per_sample"]]
            mcnemar_matrix[regime]["aspectpad_cell65_ebraillenet_vs_matched_crnn"] = exact_mcnemar_binomial_p(f4, f5)

    compact_summary = {
        "train_lexicon_size": len(train_lexicon),
        "syn_epochs": args.syn_epochs,
        "real_epochs": args.real_epochs,
        "seed": args.seed,
        "arms": {
            k: {
                "config": v["config"],
                "best_real_epoch": v["best_real_epoch"],
                "best_val_wacc": v["best_val_wacc"],
                "best_val_cer": v["best_val_cer"],
                "regimes": v["regimes"],
            }
            for k, v in all_results.items()
        },
        "mcnemar_tests": mcnemar_matrix,
    }

    summary_path = os.path.join(args.out_dir, "summary_pilot_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(compact_summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 110)
    print("ROUTE B PILOT SUMMARY (99 REAL TEST CROPS)")
    print("=" * 110)
    header = f"{'Arm':<32} | {'Greedy':<8} | {'NoLex':<8} | {'TrainLex':<8} | {'IV(48)':<8} | {'OOV(51)':<8} | {'CER':<7} | {'BCER':<7}"
    print(header)
    print("-" * 110)
    for arm_name, v in all_results.items():
        g = v["regimes"]["greedy"]
        nl = v["regimes"]["beam_no_lex"]
        tl = v["regimes"]["beam_train_lex"]
        bcer_str = f"{tl['bcer']:.4f}" if "bcer" in tl else "  N/A "
        print(
            f"{arm_name:<32} | {g['word_acc']:>6.2f}% | {nl['word_acc']:>6.2f}% | "
            f"{tl['word_acc']:>6.2f}% | {tl['iv_acc']:>6.2f}% | {tl['oov_acc']:>6.2f}% | "
            f"{tl['cer']:>6.4f} | {bcer_str:>7}"
        )
    print(f"\n[SAVED] {summary_path}")


if __name__ == "__main__":
    main()
