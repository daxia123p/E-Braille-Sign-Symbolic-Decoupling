#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read-Only CPU End-to-End & Single-Crop Deployment Benchmark (MDPI Sensors)
==========================================================================

Benchmarks the exact frozen detector (`fold0_seed123`) and seed-42 recognizers
on CPU (`torch.device("cpu")`) across all 70 disjoint test images at the
validation-selected margin r*, plus single-crop recognizer CPU latency and
process peak RSS memory. Does NOT modify any weights or existing result JSONs.
"""

import ctypes
import json
import os
import platform
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from dataset.braille_cell_dataset import make_transform
from utils.ueb_translator import braille_cells_to_english
from run_route_b_pilot import (
    build_train_lexicon,
    ctc_greedy_decode_batch,
    ctc_prefix_beam_search_single,
    get_idx2tok,
)
from run_route_b_q2_suite import ALL_Q2_ARMS, build_q2_model
from evaluate_e2e_route_b import PADDING_SETTINGS, expand_box
from evaluate_e2e_q2_rigorous import (
    RECOGNIZER_FAMILIES,
    load_disjoint_test_suite_rigorous,
    resolve_rec_ckpt,
)


def get_cpu_model_name() -> str:
    """Query clean human-readable CPU brand string on Windows/Linux."""
    try:
        if os.name == "nt":
            out = subprocess.check_output(
                ["wmic", "cpu", "get", "name"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip() and ln.strip().lower() != "name"]
            if lines:
                return lines[0]
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def get_peak_rss_mb() -> float:
    """Return process peak working set / RSS in MiB."""
    try:
        import psutil  # type: ignore
        return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 1)
    return 0.0


def main():
    device = torch.device("cpu")
    cpu_model = get_cpu_model_name()
    num_threads = int(torch.get_num_threads())
    print(f"[CPU BENCHMARK] CPU={cpu_model} | torch_threads={num_threads}")

    e2e_json_p = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_e2e_rigorous.json")
    with open(e2e_json_p, "r", encoding="utf-8") as f:
        e2e_rig = json.load(f)
    val_unb = e2e_rig["test70_unbiased_at_val_r_star"]

    test_suite = load_disjoint_test_suite_rigorous()
    train_lexicon = build_train_lexicon()

    det_ckpt = os.path.join(ROOT_DIR, "runs", "v8_nested", "fold0_seed123", "detector_baseline", "weights", "best.pt")
    assert os.path.exists(det_ckpt), f"Missing detector checkpoint: {det_ckpt}"
    det_model = YOLO(det_ckpt)

    # Warm up YOLO on CPU
    det_warmup_ms = []
    for item in test_suite[:5]:
        _ = det_model.predict(source=item["img_path"], device="cpu", conf=0.25, iou=0.45, verbose=False)

    # Measure detector-only CPU latency over all 70 test images (1 full pass + cached boxes check)
    t_det0 = time.perf_counter()
    for item in test_suite:
        _ = det_model.predict(source=item["img_path"], device="cpu", conf=0.25, iou=0.45, verbose=False)
    det_only_ms = round((time.perf_counter() - t_det0) / len(test_suite) * 1000.0, 2)
    det_warmup_ms.append(det_only_ms)
    print(f"[DET CPU ONLY] {det_only_ms:.2f} ms/img ({1000.0 / det_only_ms:.1f} FPS)")

    # Representative test crop for standalone recognizer latency
    sample_item = test_suite[0]
    with Image.open(sample_item["img_path"]) as im:
        sample_rgb = im.convert("RGB")
        sb = sample_item["canon_gts"][0]["bbox"]
        sample_crop = sample_rgb.crop(tuple(expand_box(sb, sample_rgb.width, sample_rgb.height, 0.20, 0)))

    results = {
        "hardware": {
            "cpu_model": cpu_model,
            "torch_threads": num_threads,
            "torch_version": torch.__version__,
            "device": "cpu",
        },
        "detector_only_cpu": {
            "checkpoint": "fold0_seed123/detector_baseline/best.pt",
            "mean_ms_per_image": det_only_ms,
            "fps": round(1000.0 / det_only_ms, 1),
        },
        "single_crop_recognizer_cpu_ms": {},
        "e2e_cpu_on_70_images": {},
    }

    for rec_label, arm_name in RECOGNIZER_FAMILIES:
        if rec_label == "legacy_eng62_matched_crnn":
            continue
        cfg = ALL_Q2_ARMS[arm_name]
        gm, tm, arch = cfg["geom_mode"], cfg["target_mode"], cfg["arch"]
        tf = make_transform(gm, is_train=False)
        idx2tok, num_classes = get_idx2tok(tm)
        m_rec = build_q2_model(arch, num_classes).to(device)
        m_rec.load_state_dict(
            torch.load(resolve_rec_ckpt(arm_name, 42), map_location=device, weights_only=False)["model_state_dict"],
            strict=True,
        )
        m_rec.eval()

        # Standalone single-crop forward latency on CPU (10 warmup + 50 timed)
        crop_t = tf(sample_crop).unsqueeze(0).to(device)
        with torch.no_grad():
            for _ in range(10):
                _ = m_rec(crop_t)
            t_c0 = time.perf_counter()
            for _ in range(50):
                _ = m_rec(crop_t)
            crop_ms = round((time.perf_counter() - t_c0) / 50.0 * 1000.0, 2)
        results["single_crop_recognizer_cpu_ms"][rec_label] = crop_ms

        r_name = val_unb[rec_label]["val_selected_pad"]
        pad_cfg = next(x for x in PADDING_SETTINGS if x[0] == r_name)
        lat_dict = {"pad_used": r_name}

        for dec_mode in ("greedy", "beam_train_lex"):
            runs_ms = []
            for pass_idx in range(3):
                t0 = time.perf_counter()
                with torch.no_grad():
                    for item in test_suite:
                        res = det_model.predict(source=item["img_path"], device="cpu", conf=0.25, iou=0.45, verbose=False)[0]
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
                                    _ = ctc_prefix_beam_search_single(
                                        logits,
                                        idx2tok,
                                        tm,
                                        lexicon=train_lexicon,
                                        beam_width=40,
                                        lm_weight=2.0,
                                        length_penalty=0.2,
                                    )
                elapsed_ms = (time.perf_counter() - t0) / len(test_suite) * 1000.0
                runs_ms.append(elapsed_ms)
                print(f"  [{rec_label} | {dec_mode} | pass {pass_idx+1}/3] {elapsed_ms:.2f} ms/img")

            mean_ms = float(np.mean(runs_ms))
            std_ms = float(np.std(runs_ms, ddof=1))
            lat_dict[dec_mode] = {
                "mean_ms_per_image": round(mean_ms, 2),
                "std_ms_per_image": round(std_ms, 2),
                "fps": round(1000.0 / mean_ms, 2),
            }
        results["e2e_cpu_on_70_images"][rec_label] = lat_dict

    results["hardware"]["peak_rss_mb"] = get_peak_rss_mb()

    out_path = os.path.join(ROOT_DIR, "runs", "route_b_q2", "q2_cpu_latency.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Saved CPU deployment latency audit to {out_path} (peak_rss={results['hardware']['peak_rss_mb']} MiB)")


if __name__ == "__main__":
    main()
