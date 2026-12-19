#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone Verification Smoke & Integrity Suite (`scripts/run_smoke_tests.py`)
==============================================================================

Runs 6 automated verification checks:
  1. UEB-2024 FSM unit tests & 93.94% (93/99) Oracle ceiling on ctc_test.txt
  2. Forward/backward gradient & parameter-count checks across all 4 architectures
  3. Zero-leakage dataset lineage (448 CV / 198 train / 46 val / 70 test) & RAM-cache equivalence
  4. Precomputed benchmark audit JSONs, 29 EXIF-free signage images, & VERSION.json checks
  5. Public-release repository hygiene scan across all git-tracked files (no local paths / PII)
  6. Global code integrity (-Wall py_compile, AST audit, src.* imports, CLI --help, synthetic dry-run)
"""

import ast
import os
import re
import sys
import json
import importlib
import subprocess
import tempfile
from PIL import Image
import torch
import torch.nn as nn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from utils.decoder import extract_beam_candidates
from utils.ueb_translator import braille_cells_to_english
from models.crnn import EBrailleNet, MatchedBaselineCRNN
from models.recognizer import build_sequence_recognizer
from models.str_transformers import SVTRTiny, ViTSTRTiny
from models.ulsam import ULSAM
from dataset.braille_cell_dataset import (
    BrailleCropBenchmarkDataset,
    InMemoryCachedDataset,
    build_ram_cached_synthetic_tensors,
    resolve_ctc_split_file,
)
from dataset.braille_sequence_dataset import BrailleSequenceDataset

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check_1_ueb_fsm():
    r = subprocess.run([sys.executable, os.path.join(ROOT_DIR, "src", "utils", "ueb_translator.py")], capture_output=True, text=True)
    assert r.returncode == 0, f"ueb_translator unit tests failed: {r.stderr}"

    test_txt = resolve_ctc_split_file(ROOT_DIR, "test")
    tot, exact_ci = 0, 0
    with open(test_txt, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ps = line.rstrip("\r\n").split("\t")
            tot += 1
            if braille_cells_to_english(ps[2].strip()).lower() == ps[1].strip().lower():
                exact_ci += 1
    assert tot == 99 and exact_ci == 93, f"Expected 93/99 Oracle ceiling, got {exact_ci}/{tot}"
    print(f"[PASS 1/6] UEB-2024 FSM passed (14 decode + 17 round-trip cases + {exact_ci}/{tot} = {exact_ci/tot*100:.2f}% test Oracle ceiling).")


def check_2_models_fwd_bwd():
    expected_params = {
        "matched_crnn": (MatchedBaselineCRNN, 8939073),
        "ebraillenet": (EBrailleNet, 8417090),
        "svtr_tiny": (SVTRTiny, 4130305),
        "vitstr_tiny": (ViTSTRTiny, 3489089),
    }
    x = torch.randn(2, 3, 32, 384)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    tgt = torch.randint(1, 65, (2 * 6,), dtype=torch.long)
    tlen = torch.full((2,), 6, dtype=torch.long)

    for arch_key, (cls, exp_p) in expected_params.items():
        m = build_sequence_recognizer(arch_key, num_classes=65)
        assert isinstance(m, cls)
        n_p = sum(p.numel() for p in m.parameters())
        assert n_p == exp_p, f"{arch_key} param mismatch: {n_p} != {exp_p}"
        out = m(x)
        assert out.dim() == 3 and out.size(1) == 2 and out.size(2) == 65
        loss = ctc(out.log_softmax(2), tgt, torch.full((2,), out.size(0), dtype=torch.long), tlen)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

    u = ULSAM(c1=128)
    ux = torch.randn(1, 128, 8, 8)
    uy = u(ux)
    assert uy.shape == ux.shape
    uy.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in u.parameters())
    try:
        u(torch.randn(1, 64, 8, 8))
        raise AssertionError("ULSAM failed to reject mismatched input channels")
    except ValueError:
        pass
    try:
        ULSAM(c1=128, c2=64)
        raise AssertionError("ULSAM failed to reject c2 != c1")
    except ValueError:
        pass

    for bad_tfm in (build_sequence_recognizer("svtr_tiny", num_classes=65), build_sequence_recognizer("vitstr_tiny", num_classes=65)):
        for bad_shape in ((1, 3, 24, 128), (1, 3, 32, 400)):
            try:
                bad_tfm(torch.randn(*bad_shape))
                raise AssertionError(f"{type(bad_tfm).__name__} failed to reject shape {bad_shape}")
            except ValueError:
                pass

    try:
        extract_beam_candidates(torch.randn(10, 2, 65), {1: "a"}, beam_width=5)
        raise AssertionError("extract_beam_candidates failed to reject batch B > 1")
    except ValueError:
        pass

    try:
        BrailleSequenceDataset(ROOT_DIR, txt_list_path=os.path.join(ROOT_DIR, "splits", "__nonexistent_split__.txt"))
        raise AssertionError("BrailleSequenceDataset failed to reject missing txt_list_path")
    except FileNotFoundError:
        pass

    print("[PASS 2/6] All 4 architectures, strict ULSAM, decoder & dataset invariants passed.")


def check_3_lineage_and_cache():
    def _stem(p):
        b = os.path.splitext(os.path.basename(p))[0]
        return b.split("_region")[0] if "_region" in b else b

    rec_sets = {}
    for sp in ("train", "val", "test"):
        p = resolve_ctc_split_file(ROOT_DIR, sp)
        with open(p, "r", encoding="utf-8") as f:
            rec_sets[sp] = {_stem(l.split("\t")[0]) for l in f if l.strip()}
    assert (len(rec_sets["train"]), len(rec_sets["val"]), len(rec_sets["test"])) == (198, 46, 70)
    assert len(rec_sets["train"] & rec_sets["test"]) == 0
    assert len(rec_sets["val"] & rec_sets["test"]) == 0
    assert len(rec_sets["train"] & rec_sets["val"]) == 0

    cv_imgs = set()
    for k in range(5):
        for part in ("inner_train", "inner_val", "outer_val"):
            sp_p = os.path.join(ROOT_DIR, "splits", f"fold{k}_{part}.txt")
            with open(sp_p, "r", encoding="utf-8") as f:
                imgs = {_stem(l.strip()) for l in f if l.strip()}
            assert len(imgs & rec_sets["test"]) == 0, f"Overlap in fold{k}_{part}"
            cv_imgs.update(imgs)
    assert len(cv_imgs) == 448
    assert len(cv_imgs | rec_sets["train"] | rec_sets["val"] | rec_sets["test"]) == 523

    syn_lbl = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "synthetic", "labels.txt")
    if os.path.exists(syn_lbl):
        ds_syn = BrailleCropBenchmarkDataset(ROOT_DIR, "synthetic", "val", "aspect_pad", "braille_cell_65", is_train=False)
        ds_syn.samples = ds_syn.samples[:5]
        u8 = build_ram_cached_synthetic_tensors(ds_syn, max_workers=2)
        c_ds = InMemoryCachedDataset(ds_syn, u8)
        max_diff = max(float((ds_syn[i][0] - c_ds[i][0]).abs().max()) for i in range(5))
        assert max_diff < 1e-6, f"RAM cache diff {max_diff}"
        print(f"[PASS 3/6] Zero-leakage lineage (448 CV / 198 train / 46 val / 70 test; 523 unique) & RAM cache diff={max_diff:.2e}.")
    else:
        print("[PASS 3/6] Zero-leakage lineage (448 CV / 198 train / 46 val / 70 test; 523 unique scenes) verified.")


def check_4_results_and_dataset():
    req_json = (
        "q2_master_audit.json",
        "q2_e2e_rigorous.json",
        "q2_p0_diagnostics.json",
        "q2_cpu_latency.json",
        "occlusion_oof_fixed.json",
    )
    res_dir = os.path.join(ROOT_DIR, "results")
    loaded = {}
    for fn in req_json:
        p = os.path.join(res_dir, fn)
        assert os.path.exists(p), f"Missing precomputed result JSON: {p}"
        with open(p, "r", encoding="utf-8") as f:
            loaded[fn] = json.load(f)

    svtr_acc = loaded["q2_master_audit.json"]["arms"]["aspectpad_cell65_svtr_tiny"]["regimes"]["beam_train_lex"]["word_acc"]["mean"]
    assert abs(svtr_acc - 72.06) < 0.02, f"Unexpected SVTR-Tiny word_acc={svtr_acc}"
    e2e_svtr = loaded["q2_e2e_rigorous.json"]["test70_unbiased_at_val_r_star"]["route_b_cell65_svtr_tiny"]["grid_3x3"]["beam_train_lex"]["f1_mean"]
    assert abs(e2e_svtr - 54.51) < 0.02, f"Unexpected E2E F1={e2e_svtr}"

    ver_p = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "VERSION.json")
    assert os.path.exists(ver_p), "Missing data/E-Braille-Sign/VERSION.json"
    with open(ver_p, "r", encoding="utf-8") as f:
        ver = json.load(f)
    assert ver["dataset_lineage"]["quality_verified_benchmark_images"] == 448

    img_dir = os.path.join(ROOT_DIR, "data", "E-Braille-Sign", "images")
    sup_imgs = []
    for sub in ("train", "val"):
        sd = os.path.join(img_dir, sub)
        if not os.path.isdir(sd):
            continue
        for fn in sorted(os.listdir(sd)):
            if fn.lower().endswith(".jpg") and int(os.path.splitext(fn)[0]) >= 555:
                fp = os.path.join(sd, fn)
                with Image.open(fp) as im:
                    assert len(im.getexif()) == 0, f"EXIF tag present in redistributed image: {fp}"
                sup_imgs.append(fp)
    assert len(sup_imgs) == 29, f"Expected 29 EXIF-stripped smartphone images, got {len(sup_imgs)}"
    print("[PASS 4/6] Precomputed audit JSONs (5 files), VERSION.json & 29 0-EXIF smartphone signage images verified.")


def check_5_public_hygiene():
    res = subprocess.run(["git", "ls-files"], cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8")
    tracked = [x.strip() for x in res.stdout.splitlines() if x.strip()]
    assert len(tracked) > 0, "No git-tracked files found"

    patterns = [
        ("win_user_path", re.compile(r"[A-Za-z]:\\[Uu]sers\\")),
        ("mac_user_path", re.compile(r"/[Uu]sers/[A-Za-z0-9_.-]+")),
        ("user_handle", re.compile("cwh" + "xy")),
        ("proj_tag", re.compile("Pro" + "05")),
        ("old_cn_doc", re.compile("xiao" + "lunwen")),
        ("other_journal", re.compile("ijdar", re.IGNORECASE)),
    ]
    bad_hits = []
    for rel_p in tracked:
        if rel_p.endswith((".png", ".pdf", ".docx", ".jpg", ".pt", ".pth")):
            continue
        abs_p = os.path.join(ROOT_DIR, rel_p)
        if not os.path.exists(abs_p):
            continue
        with open(abs_p, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        for pname, rx in patterns:
            if rel_p == "scripts/run_smoke_tests.py" and pname == "other_journal":
                continue
            for m in rx.finditer(txt):
                bad_hits.append((rel_p, pname, m.group(0)))
    assert not bad_hits, f"Public release hygiene violations found: {bad_hits[:10]}"
    print(f"[PASS 5/6] Public release hygiene scan passed across {len(tracked)} git-tracked files (0 violations).")


def check_6_global_code_integrity():
    res = subprocess.run(["git", "ls-files"], cwd=ROOT_DIR, capture_output=True, text=True, encoding="utf-8", check=True)
    tracked_py = sorted(x.strip() for x in res.stdout.splitlines() if x.strip().endswith(".py"))
    assert tracked_py, "No tracked Python files found"

    py_abs = [os.path.join(ROOT_DIR, p) for p in tracked_py]
    comp = subprocess.run([sys.executable, "-Wall", "-Werror", "-m", "py_compile", *py_abs], capture_output=True, text=True)
    assert comp.returncode == 0, f"py_compile (-Wall -Werror) failed:\n{comp.stderr}\n{comp.stdout}"

    forbidden_tokens = ("deliver" + "ables", "braille" + "_map")
    for rel_p in tracked_py:
        abs_p = os.path.join(ROOT_DIR, rel_p)
        with open(abs_p, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=rel_p)
        with_open_ids = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.With):
                for item in node.items:
                    ce = item.context_expr
                    if isinstance(ce, ast.Call) and isinstance(ce.func, ast.Name) and ce.func.id == "open":
                        with_open_ids.add(id(ce))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                assert id(node) in with_open_ids, f"Unclosed open() in {rel_p}:{node.lineno}"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in node.args.defaults + node.args.kw_defaults:
                    assert not (d is not None and isinstance(d, (ast.List, ast.Dict, ast.Set))), (
                        f"Mutable default argument in {rel_p}:{node.lineno} ({node.name})"
                    )
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except: in {rel_p}:{node.lineno}"
        if rel_p != "scripts/run_smoke_tests.py":
            for tok in forbidden_tokens:
                assert tok not in src, f"Forbidden stale path/module token {tok!r} in {rel_p}"

    src_modules = []
    for rel_p in tracked_py:
        if rel_p.startswith("src/"):
            mod = rel_p[4:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            if mod:
                src_modules.append(mod)
    for mod in sorted(set(src_modules)):
        importlib.import_module(mod)

    root_imp = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import src.models.recognizer, src.models.crnn, src.models.str_transformers, "
                "src.models.gbc, src.models.ulsam, src.models.sd_iou_loss, "
                "src.dataset.braille_cell_dataset, src.dataset.braille_sequence_dataset, "
                "src.utils.decoder, src.utils.evaluator, src.utils.ueb_translator"
            ),
        ],
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert root_imp.returncode == 0, f"Root package import (`import src.*`) failed:\n{root_imp.stderr}"

    flk_probe = subprocess.run([sys.executable, "-m", "flake8", "--version"], capture_output=True, text=True)
    if flk_probe.returncode == 0:
        flk = subprocess.run(
            [sys.executable, "-m", "flake8", "--select=F,E9,W6", *py_abs],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert flk.returncode == 0, f"flake8 (--select=F,E9,W6) failed:\n{flk.stdout}\n{flk.stderr}"

    argparse_scripts = []
    for rel_p in tracked_py:
        if rel_p.startswith("scripts/") and rel_p != "scripts/run_smoke_tests.py":
            with open(os.path.join(ROOT_DIR, rel_p), "r", encoding="utf-8") as f:
                tree_cli = ast.parse(f.read(), filename=rel_p)
            uses_cli = any(
                (isinstance(n, ast.Attribute) and n.attr == "ArgumentParser")
                or (isinstance(n, ast.Name) and n.id == "ArgumentParser")
                for n in ast.walk(tree_cli)
            )
            if uses_cli:
                argparse_scripts.append(rel_p)
    for rel_p in argparse_scripts:
        hr = subprocess.run(
            [sys.executable, "-W", "error::SyntaxWarning", os.path.join(ROOT_DIR, rel_p), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert hr.returncode == 0, f"--help failed on {rel_p}: {hr.stderr}"

    with tempfile.TemporaryDirectory() as tmpdir:
        syn_out = os.path.join(tmpdir, "synthetic")
        gen_r = subprocess.run(
            [
                sys.executable, "-W", "error::SyntaxWarning",
                os.path.join(ROOT_DIR, "scripts", "generate_synthetic_ebsign_braille.py"),
                "--output_root", syn_out,
                "--num_train", "2",
                "--num_val", "2",
                "--seed", "42",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert gen_r.returncode == 0, f"Synthetic dry-run failed:\n{gen_r.stderr}\n{gen_r.stdout}"
        ds_tmp = BrailleCropBenchmarkDataset(
            ROOT_DIR, "synthetic", "val", "aspect_pad", "braille_cell_65", is_train=False, data_dir=tmpdir
        )
        assert len(ds_tmp) == 2, f"Expected 2 synthetic val samples, got {len(ds_tmp)}"
        u8_tmp = build_ram_cached_synthetic_tensors(ds_tmp, max_workers=1)
        c_tmp = InMemoryCachedDataset(ds_tmp, u8_tmp)
        tmp_diff = max(float((ds_tmp[i][0] - c_tmp[i][0]).abs().max()) for i in range(len(ds_tmp)))
        assert tmp_diff < 1e-6, f"Temp synthetic RAM cache diff {tmp_diff}"

    print(
        f"[PASS 6/6] Global code integrity passed ({len(tracked_py)} py files -Wall clean, "
        f"{len(src_modules)} src modules imported, {len(argparse_scripts)} CLI --help + synthetic dry-run OK)."
    )


def main():
    print("=" * 72)
    print("RUNNING E-BRAILLE-SIGN STANDALONE VERIFICATION & RELEASE HYGIENE SUITE")
    print("=" * 72)
    check_1_ueb_fsm()
    check_2_models_fwd_bwd()
    check_3_lineage_and_cache()
    check_4_results_and_dataset()
    check_5_public_hygiene()
    check_6_global_code_integrity()
    print("=" * 72)
    print("[ALL 6 SMOKE CHECKS PASSED]")


if __name__ == "__main__":
    main()
