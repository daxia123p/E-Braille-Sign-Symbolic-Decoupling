# E-Braille-Sign Symbolic Decoupling

Official code, deterministic UEB-2024 finite-state parser, zero-leakage dataset splits, precomputed benchmark summaries, and 29 EXIF-stripped smartphone signage photographs for:

> **"Decoupling Visual Dot-Lattice Sensing from Linguistic Grammar: Aspect-Preserving Braille Cell Modeling and Deterministic UEB Decoding for Natural-Scene Camera-Based Assistive Reading"** (*Sensors*, MDPI)  
> Yu Sun, Wenhao Chen*, Wenhui Zhao, Haoran Sun, Yifan Gong, and Yaxuan Zhang (Changchun University)

## Core Methodology
1. **AspectPad (`32×384`) & Geometric Disentanglement** ([`src/dataset/braille_cell_dataset.py`](src/dataset/braille_cell_dataset.py)): Proportional scaling to fixed height `H=32` onto a `32×384` canvas (`T=95` CRNN frames / `T=96` Transformer tokens), controlled against isotropic `Stretch (32×128)`, `Stretch (32×384)`, and `AspectPad-Zero`.
2. **65-Class Braille Cell CTC + Deterministic UEB-2024 FSM** ([`src/utils/ueb_translator.py`](src/utils/ueb_translator.py), [`src/utils/decoder.py`](src/utils/decoder.py)): Decouples physical 6-dot cell sensing (`blank`, `space`, and cells `U+2801`–`U+283F`) from deterministic Unified English Braille (UEB) Grade 1 finite-state parsing and width-`40` train-lexicon prefix beam rescoring.
3. **Cross-Architecture Comparison** ([`src/models/crnn.py`](src/models/crnn.py), [`src/models/str_transformers.py`](src/models/str_transformers.py), [`src/models/recognizer.py`](src/models/recognizer.py)): Benchmarks `MatchedBaselineCRNN` (`8.94M`), `EBrailleNet` (`8.42M`), recurrent-free local-global `SVTR-Tiny` (`4.13M`), and pure-patch `ViTSTR-Tiny` (`3.49M`).
4. **Validation-Locked OOF Selection & Multi-Seed E2E Spotting** ([`scripts/tune_beam_on_val_q2.py`](scripts/tune_beam_on_val_q2.py), [`scripts/evaluate_e2e_q2_rigorous.py`](scripts/evaluate_e2e_q2_rigorous.py), [`scripts/evaluate_p0_diagnostics.py`](scripts/evaluate_p0_diagnostics.py)): Selects beam weights `(alpha*, lambda*)` on 102 validation crops and symmetric box margin `r*` on a 46-image (102-crop) OOF validation suite prior to evaluating 70 disjoint test scenes (`99` canonical crops + `14` non-canonical boxes under `Strict-113`), plus `M=70` cluster bootstrap and Holm–Bonferroni correction across the 13-comparison pre-specified family.

## Key Benchmark Results (11 Arms × 3 Seeds: 42, 123, 456)
- **99 Canonical Test Crops (`70` Disjoint Photos; `M=70` Cluster Bootstrap + Holm–Bonferroni)**:
  - Stretched Baseline `MatchedBaselineCRNN (Stretch 32×128 + Eng-62)`: `40.40 ± 5.34%` Greedy / `45.79 ± 5.75%` Fixed TL (`13.89 ± 6.70%` Strict OOV `N=48`, `0.2243` CER)
  - Pure Aspect Preservation (`MatchedBaselineCRNN`, `W=384, T=95`): `Stretch (32×384) = 54.55 ± 1.01%` → `AspectPad-BM = 69.70 ± 7.63%` (**+15.15 pp**, Holm `p <= 0.0013`); `AspectPad-Zero = 73.40 ± 2.10%`
  - Symbolic Decoupling (`AspectPad 32×384`, `Cell-65 + UEB` vs `Eng-62`, all Holm `p <= 0.0013`):
    - `MatchedBaselineCRNN` (`6.14 ms/crop` GPU): `50.17%` → `69.70 ± 7.63%` (**+19.53 pp**, `79.41%` on Long `>= 7` tier)
    - `EBrailleNet` (`6.15 ms/crop` GPU): `71.05 ± 8.71%` Greedy / `72.39 ± 6.87%` Fixed TL (`58.33 ± 14.58%` Strict OOV)
    - **`SVTR-Tiny`** (`4.13M`, `1.98 ms/crop` GPU): `55.89%` → **`72.06 ± 0.58%`** (**+16.16 pp**, **`61.81 ± 2.41%`** Strict OOV, `87.26 ± 1.70%` Long `>= 7` tier)
    - `ViTSTR-Tiny` (`3.49M`, `1.09 ms/crop` GPU): `19.19%` → `33.33 ± 7.07%` (**+14.14 pp**; `-38.72 pp` vs `SVTR-Tiny` without local convolutional mixing)
- **70-Image Disjoint E2E Spotting (`r*` Locked on 46-Image OOF Suite)**:
  - `YOLO11n` Front-End: `64.08 ± 5.66%` AP50 (Fold-0, 3 seeds) / `66.01 ± 8.10%` AP50 (15 checkpoints, 5 folds × 3 seeds)
  - Direct `Eng-62` (`r*=10%`): `28.14 ± 2.77%` Paired F1 (`38.07 ± 5.00%` Matched WAcc)
  - **`SVTR-Tiny` (`Cell-65 + UEB`, `r*=20%`)**: **`54.26 ± 6.01%`** Paired F1 / **`54.51 ± 5.00%`** `3×3` Grid F1 (`72.94%` Paired / `73.43%` Grid Matched WAcc; **`26.19 ms/img = 38.2 FPS`** RTX 5060 GPU; **`183.05 ms/img = 5.46 FPS`** CPU on Intel Core i9-14900HX)
  - Zero-Retraining Box Consensus (`det >= 0.25, r*=+20%`): `59.81%` (`1/3`-vote 3-seed `SVTR-Tiny`, `p=0.0210`), **`65.42%`** (`1/3`-vote 9-ckpt consensus, `p=0.0001`), **`67.82%`** (`2/3`-vote, `78.67%` Precision, `89.39%` Matched WAcc)
- **5-Fold OOF Bounding-Box Occlusion Audit (`448` Images, `940` GT Boxes)**:
  - Baseline `YOLO11n`: `51.89%` AP50 (Full Image) → `0.0250%` (`-99.95%` Zeroed) → `0.0058%` (`-99.99%` 3px Ring Median Fill)

## Repository Layout
- `src/` — Model backbones (`crnn.py`, `str_transformers.py`, `recognizer.py`, `gbc.py`, `ulsam.py`), dataset loaders (`braille_cell_dataset.py`, `braille_sequence_dataset.py`), CTC prefix beam decoder (`decoder.py`), COCO evaluator (`evaluator.py`), and deterministic UEB-2024 translator (`ueb_translator.py`).
- `scripts/` — Multi-seed synthetic/real training, validation beam tuning, OOF occlusion evaluation, OOF + `3×3` E2E spotting, multi-model consensus diagnostics, CPU latency profiler, synthetic renderer, and standalone verification smoke suite (`run_smoke_tests.py`).
- `configs/` & `splits/` — 5-fold cross-validation YAML configs and image-disjoint sequence/detection splits (499 Grade 1 English + UEB-2024 Unicode annotations).
- `data/E-Braille-Sign/` — `VERSION.json` lineage metadata and the 29 EXIF-stripped author smartphone signage captures (`CC BY-NC-SA 4.0`).
- `results/` — Precomputed sanitized audit summaries (`q2_master_audit.json`, `q2_e2e_rigorous.json`, `q2_p0_diagnostics.json`, `q2_cpu_latency.json`, `occlusion_oof_fixed.json`) matching all tables and statistics in the manuscript.

## Dataset Provenance & Setup for Full Training
- **Public Base Images (`1.jpg`–`554.jpg`, 526 staged images, NOT included in this repo)**: Download directly from Lu et al. (2024), *"Natural Scene Braille Character Recognition Dataset"*, Science Data Bank (`https://doi.org/10.57760/sciencedb.j00188.00007`), licensed under **`CC BY-NC-ND 4.0`**. After downloading, place images into `data/E-Braille-Sign/images/{train,val,test}/` according to `splits/`.
- **Included Supplemental Signage Imagery (`555.jpg`–`590.jpg`, 29 EXIF-stripped images)**: Redistributed under **`CC BY-NC-SA 4.0`** (`555`–`578`, `580`, `584`, `586`, `588`, `590.jpg`). All `7` reference boards (`579`, `581`–`583`, `585`, `587`, `589.jpg`) used strictly in detection/train/val are omitted from raw image redistribution while retaining their annotation manifests in `splits/`.
- **562-to-523 Dataset Closure**: Removing 39 duplicate or non-usable frames leaves `523` unique scenes (`448` 5-fold CV detection pool + `70` 100%-ScienceDB held-out test scenes + `5` recognition-only train/val photos).

## Quick Verification & Reproduction
```bash
pip install -r requirements.txt

# 1. Run standalone verification & integrity suite (UEB-2024 FSM, 4 architectures, zero-leakage splits, precomputed results & synthetic dry-run)
python scripts/run_smoke_tests.py

# 2. Run deterministic UEB-2024 FSM unit tests
python src/utils/ueb_translator.py

# 3. Reproduce synthetic corpus, multi-seed training, tuning & evaluations (requires ScienceDB base images placed under data/E-Braille-Sign/)
python scripts/generate_synthetic_ebsign_braille.py
python -u scripts/run_route_b_multiseed.py
python -u scripts/run_route_b_q2_suite.py
python -u scripts/tune_beam_on_val_q2.py
python -u scripts/evaluate_occlusion_oof_fixed.py
python -u scripts/evaluate_e2e_q2_rigorous.py
python -u scripts/evaluate_p0_diagnostics.py
python -u scripts/benchmark_cpu_latency_sensors.py
python -u scripts/compile_q2_master_audit.py
```

## License
Code (`src/`, `scripts/`, `configs/`) is released under the **MIT License**; original sequence annotations (`splits/`), audit summaries (`results/`), and the 29 EXIF-stripped signage captures (`data/E-Braille-Sign/images/`) are released under **CC BY-NC-SA 4.0**. See [`LICENSE`](LICENSE).
