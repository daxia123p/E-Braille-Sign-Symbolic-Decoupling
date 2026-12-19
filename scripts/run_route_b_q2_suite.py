#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Route B — SCI Q2 Experimental Suite (`runs/route_b_q2/`)
=========================================================

Complete 11-Arm x 3-Seed (42, 123, 456) Controlled Experimental Matrix:
  Reused Phase-2 Arms (runs/route_b_phase2/multiseed):
    1. stretch_eng62_matched_crnn
    2. aspectpad_eng62_matched_crnn
    3. stretch_cell65_matched_crnn
    4. aspectpad_cell65_matched_crnn
    5. aspectpad_cell65_ebraillenet

  New Q2 Arms (runs/route_b_q2/multiseed):
    6. stretch384_cell65_matched_crnn       (stretch_384, braille_cell_65, matched_crnn)
    7. aspectpad_zero_cell65_matched_crnn   (aspect_pad_zero, braille_cell_65, matched_crnn)
    8. aspectpad_eng62_svtr_tiny            (aspect_pad, english_62, svtr_tiny)
    9. aspectpad_cell65_svtr_tiny           (aspect_pad, braille_cell_65, svtr_tiny)
   10. aspectpad_eng62_vitstr_tiny          (aspect_pad, english_62, vitstr_tiny)
   11. aspectpad_cell65_vitstr_tiny         (aspect_pad, braille_cell_65, vitstr_tiny)
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from models.recognizer import build_sequence_recognizer
from dataset.braille_cell_dataset import (
    BrailleCropBenchmarkDataset,
    InMemoryCachedDataset,
    build_ram_cached_synthetic_tensors,
    collate_fn_route_b,
)
from utils.ueb_translator import (
    NUM_CELL_CLASSES,
    braille_cells_to_english,
    clean_braille_cells,
)
from run_route_b_pilot import (
    set_seed,
    seed_worker,
    levenshtein,
    ctc_greedy_decode_batch,
    ctc_prefix_beam_search_single,
    build_train_lexicon,
    get_idx2tok,
    evaluate_val_greedy,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEEDS = [42, 123, 456]

PHASE2_REUSED_ARMS = {
    "stretch_eng62_matched_crnn": {"geom_mode": "stretch", "target_mode": "english_62", "arch": "matched_crnn"},
    "aspectpad_eng62_matched_crnn": {"geom_mode": "aspect_pad", "target_mode": "english_62", "arch": "matched_crnn"},
    "stretch_cell65_matched_crnn": {"geom_mode": "stretch", "target_mode": "braille_cell_65", "arch": "matched_crnn"},
    "aspectpad_cell65_matched_crnn": {"geom_mode": "aspect_pad", "target_mode": "braille_cell_65", "arch": "matched_crnn"},
    "aspectpad_cell65_ebraillenet": {"geom_mode": "aspect_pad", "target_mode": "braille_cell_65", "arch": "ebraillenet"},
}

NEW_Q2_ARMS = {
    "stretch384_cell65_matched_crnn": {"geom_mode": "stretch_384", "target_mode": "braille_cell_65", "arch": "matched_crnn"},
    "aspectpad_zero_cell65_matched_crnn": {"geom_mode": "aspect_pad_zero", "target_mode": "braille_cell_65", "arch": "matched_crnn"},
    "aspectpad_eng62_svtr_tiny": {"geom_mode": "aspect_pad", "target_mode": "english_62", "arch": "svtr_tiny"},
    "aspectpad_cell65_svtr_tiny": {"geom_mode": "aspect_pad", "target_mode": "braille_cell_65", "arch": "svtr_tiny"},
    "aspectpad_eng62_vitstr_tiny": {"geom_mode": "aspect_pad", "target_mode": "english_62", "arch": "vitstr_tiny"},
    "aspectpad_cell65_vitstr_tiny": {"geom_mode": "aspect_pad", "target_mode": "braille_cell_65", "arch": "vitstr_tiny"},
}

ALL_Q2_ARMS = {**PHASE2_REUSED_ARMS, **NEW_Q2_ARMS}


def build_q2_model(arch: str, num_classes: int):
    return build_sequence_recognizer(arch, num_classes=num_classes)


def is_transformer_arch(arch: str) -> bool:
    return arch in ("svtr_tiny", "vitstr_tiny")


def build_warmup_cosine_scheduler(optimizer, warmup_steps: int, total_steps: int, lr_start: float, lr_peak: float, lr_min: float):
    """Per-step linear warmup followed by cosine annealing."""

    def lr_lambda(step: int):
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            ratio = step / float(max(warmup_steps, 1))
            lr = lr_start + ratio * (lr_peak - lr_start)
        else:
            progress = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
            progress = min(max(progress, 0.0), 1.0)
            lr = lr_min + 0.5 * (lr_peak - lr_min) * (1.0 + math.cos(math.pi * progress))
        return lr / lr_peak

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_syn_ram_cache(cache_dict: dict, geom_mode: str):
    if geom_mode not in cache_dict:
        print(f"  [RAM CACHE] Pre-loading synthetic train/val into uint8 RAM for geom={geom_mode} ...")
        t0 = time.time()
        base_tr = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "train", geom_mode, "braille_cell_65", is_train=False)
        base_va = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "val", geom_mode, "braille_cell_65", is_train=False)
        u8_tr = build_ram_cached_synthetic_tensors(base_tr, max_workers=8)
        u8_va = build_ram_cached_synthetic_tensors(base_va, max_workers=8)
        cache_dict[geom_mode] = (u8_tr, u8_va)
        mb = (u8_tr.numel() + u8_va.numel()) / (1024.0 * 1024.0)
        print(f"  [RAM CACHE] Ready ({len(base_tr)} train, {len(base_va)} val, {mb:.1f} MB) in {time.time() - t0:.1f}s")
    return cache_dict[geom_mode]


def run_single_q2_arm(arm_name: str, seed: int, cfg: dict, args, device: torch.device, train_lexicon: set, ram_cache: dict):
    if args.syn_epochs < 1 or args.real_epochs < 1:
        raise ValueError("syn_epochs and real_epochs must be >= 1")
    run_name = f"{arm_name}_seed{seed}"
    arm_dir = os.path.join(args.out_dir, run_name)
    eval_json_path = os.path.join(arm_dir, "eval_test_99.json")
    if os.path.exists(eval_json_path) and not args.force:
        print(f"[SKIP] {run_name}: {eval_json_path} already exists.")
        with open(eval_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.makedirs(arm_dir, exist_ok=True)
    set_seed(seed)

    geom_mode = cfg["geom_mode"]
    target_mode = cfg["target_mode"]
    arch = cfg["arch"]
    idx2tok, num_classes = get_idx2tok(target_mode)
    is_tfm = is_transformer_arch(arch)

    print("\n" + "=" * 86)
    print(f"[Q2 ARM] {run_name} | geom={geom_mode} | target={target_mode} ({num_classes} cls) | arch={arch}")
    print("=" * 86)

    # Synthetic datasets backed by bit-exact RAM cache
    u8_tr, u8_va = get_syn_ram_cache(ram_cache, geom_mode)
    syn_train_base = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "train", geom_mode, target_mode, is_train=False)
    syn_val_base = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "val", geom_mode, target_mode, is_train=False)
    syn_train_ds = InMemoryCachedDataset(syn_train_base, u8_tr)
    syn_val_ds = InMemoryCachedDataset(syn_val_base, u8_va)

    real_train_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "train", geom_mode, target_mode, is_train=True)
    real_val_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "val", geom_mode, target_mode, is_train=False)
    real_test_ds = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "test", geom_mode, target_mode, is_train=False)

    g_syn = torch.Generator()
    g_syn.manual_seed(seed)
    syn_train_loader = DataLoader(
        syn_train_ds,
        batch_size=args.syn_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn_route_b,
        pin_memory=(device.type == "cuda"),
        generator=g_syn,
    )
    syn_val_loader = DataLoader(
        syn_val_ds,
        batch_size=args.syn_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn_route_b,
        pin_memory=(device.type == "cuda"),
    )

    g_real = torch.Generator()
    g_real.manual_seed(seed)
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

    model = build_q2_model(arch, num_classes).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    # ------------------------------------------------------------------
    # Stage 1: Synthetic Pretraining (12 epochs)
    # ------------------------------------------------------------------
    best_syn_path = os.path.join(arm_dir, "best_syn.pt")
    syn_history = []
    if os.path.exists(best_syn_path) and not args.force:
        print(f"  [Stage 1] Found existing {best_syn_path}, skipping synthetic pretraining.")
        ckpt_syn = torch.load(best_syn_path, map_location=device, weights_only=False)
        best_syn_acc = float(ckpt_syn.get("va_greedy_acc", 0.0))
    else:
        steps_per_ep_syn = len(syn_train_loader)
        if is_tfm:
            optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
            scheduler = build_warmup_cosine_scheduler(
                optimizer,
                warmup_steps=1 * steps_per_ep_syn,
                total_steps=args.syn_epochs * steps_per_ep_syn,
                lr_start=5e-5,
                lr_peak=5e-4,
                lr_min=1e-5,
            )
        else:
            optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.syn_epochs, 1), eta_min=1e-5)

        best_syn_loss = float("inf")
        best_syn_acc = 0.0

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
                if is_tfm:
                    scheduler.step()

                tr_loss_sum += float(loss.item()) * b_size
                tr_cnt += b_size

            if not is_tfm:
                scheduler.step()
            tr_loss = tr_loss_sum / max(tr_cnt, 1)
            va_loss, va_wacc, va_cer = evaluate_val_greedy(model, syn_val_loader, device, target_mode, idx2tok, criterion)
            dt = time.time() - t0
            print(f"  [Syn Ep {ep:02d}/{args.syn_epochs:02d}] tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | va_greedy_acc={va_wacc:.2f}% | {dt:.1f}s")
            syn_history.append({"epoch": ep, "tr_loss": round(tr_loss, 5), "va_loss": round(va_loss, 5), "va_greedy_acc": round(va_wacc, 2), "sec": round(dt, 2)})

            if va_loss < best_syn_loss:
                best_syn_loss = va_loss
                best_syn_acc = va_wacc
                torch.save({"model_state_dict": model.state_dict(), "epoch": ep, "va_loss": va_loss, "va_greedy_acc": va_wacc}, best_syn_path)

    # ------------------------------------------------------------------
    # Stage 2: Real Physical Fine-Tuning (60 epochs, select on 102 val)
    # ------------------------------------------------------------------
    ckpt_syn = torch.load(best_syn_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt_syn["model_state_dict"], strict=True)

    best_real_path = os.path.join(arm_dir, "best_real.pt")
    steps_per_ep_real = len(real_train_loader)
    if is_tfm:
        optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            warmup_steps=3 * steps_per_ep_real,
            total_steps=args.real_epochs * steps_per_ep_real,
            lr_start=2e-5,
            lr_peak=2e-4,
            lr_min=1e-5,
        )
    else:
        optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.real_epochs, 1), eta_min=1e-5)

    best_val_key = (-1.0, -1.0, -float("inf"))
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
            if is_tfm:
                scheduler.step()

            tr_loss_sum += float(loss.item()) * b_size
            tr_cnt += b_size

        if not is_tfm:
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
        "arm_name": run_name,
        "config": cfg,
        "num_classes": num_classes,
        "best_syn_va_greedy_acc": round(best_syn_acc, 2),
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
        f"  [TEST 99] {run_name} | BestValEp={result['best_real_epoch']} (Val={result['best_val_wacc']:.2f}%) | "
        f"Greedy={summary_regimes['greedy']['word_acc']:.2f}% (OOV={summary_regimes['greedy']['oov_acc']:.2f}%) | "
        f"BeamNoLex={summary_regimes['beam_no_lex']['word_acc']:.2f}% | "
        f"TrainLex={summary_regimes['beam_train_lex']['word_acc']:.2f}% (IV={summary_regimes['beam_train_lex']['iv_acc']:.2f}%, OOV={summary_regimes['beam_train_lex']['oov_acc']:.2f}%, CER={summary_regimes['beam_train_lex']['cer']:.4f})"
    )
    return result


def profile_architectures(device: torch.device, out_path: str):
    """Profile exact parameter counts and single-crop GPU inference latency across all 4 architectures."""
    ds_test = BrailleCropBenchmarkDataset(ROOT_DIR, "real", "test", "aspect_pad", "braille_cell_65", is_train=False)
    imgs = [ds_test[i][0].unsqueeze(0).to(device) for i in range(len(ds_test))]

    specs = [
        ("MatchedBaselineCRNN", "matched_crnn", os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", "aspectpad_cell65_matched_crnn_seed42", "best_real.pt")),
        ("EBrailleNet", "ebraillenet", os.path.join(ROOT_DIR, "runs", "route_b_phase2", "multiseed", "aspectpad_cell65_ebraillenet_seed42", "best_real.pt")),
        ("SVTRTiny", "svtr_tiny", os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", "aspectpad_cell65_svtr_tiny_seed42", "best_real.pt")),
        ("ViTSTRTiny", "vitstr_tiny", os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed", "aspectpad_cell65_vitstr_tiny_seed42", "best_real.pt")),
    ]

    profile = {}
    for label, arch, ckpt_p in specs:
        model = build_q2_model(arch, NUM_CELL_CLASSES).to(device)
        if os.path.exists(ckpt_p):
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        with torch.no_grad():
            for i in range(min(10, len(imgs))):
                _ = model(imgs[i])
            if device.type == "cuda":
                torch.cuda.synchronize()

            lat_runs = []
            for _ in range(3):
                t0 = time.perf_counter()
                for x in imgs:
                    _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                lat_runs.append((time.perf_counter() - t0) / len(imgs) * 1000.0)

        profile[label] = {
            "arch": arch,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "forward_ms_per_crop_mean": round(float(np.mean(lat_runs)), 3),
            "forward_ms_per_crop_std": round(float(np.std(lat_runs, ddof=1)), 3),
        }
        print(f"[PROFILE] {label:<20}: params={total_params:,} | {profile[label]['forward_ms_per_crop_mean']:.3f} ± {profile[label]['forward_ms_per_crop_std']:.3f} ms/crop")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)
    print(f"[SAVED] {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Route B Q2 Experimental Suite")
    parser.add_argument("--syn-epochs", type=int, default=12)
    parser.add_argument("--real-epochs", type=int, default=60)
    parser.add_argument("--syn-batch-size", type=int, default=64)
    parser.add_argument("--real-batch-size", type=int, default=16)
    parser.add_argument("--arms", nargs="+", default=list(NEW_Q2_ARMS.keys()), choices=list(NEW_Q2_ARMS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--out-dir", type=str, default=os.path.join(ROOT_DIR, "runs", "route_b_q2", "multiseed"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()

    args.out_dir = os.path.abspath(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    os.makedirs(os.path.dirname(args.out_dir), exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    profile_path = os.path.join(os.path.dirname(args.out_dir), "q2_arch_profile.json")
    if args.profile_only:
        profile_architectures(device, profile_path)
        return

    train_lexicon = build_train_lexicon()
    ram_cache = {}
    for arm_name in args.arms:
        cfg = NEW_Q2_ARMS[arm_name]
        for seed in args.seeds:
            run_single_q2_arm(arm_name, seed, cfg, args, device, train_lexicon, ram_cache)

    profile_architectures(device, profile_path)


if __name__ == "__main__":
    main()
