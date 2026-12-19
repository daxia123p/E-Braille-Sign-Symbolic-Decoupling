#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified Stretch & AspectRatioPadResize Dataset Loader for Braille Sequence Recognition.

Supports:
- source: "synthetic" (20,000 train / 2,000 val) or "real" (298 train / 102 val / 99 test)
- geom_mode: "stretch" (32x128), "stretch_384" (32x384),
             "aspect_pad" (H=32, W_max=384, border-mean right padding), or
             "aspect_pad_zero" (H=32, W_max=384, (0,0,0) black right padding)
- target_mode: "english_62" (62-class English CTC) or "braille_cell_65" (blank + space + 63 Braille cells)
"""

import os
import json
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageOps

try:
    from ..utils.ueb_translator import CELL2IDX, clean_braille_cells
except ImportError:
    from utils.ueb_translator import CELL2IDX, clean_braille_cells


def resolve_ctc_split_file(root_dir: str, split: str) -> str:
    """Resolve canonical CTC split manifest (train/val/test) across data/ and splits/."""
    assert split in ("train", "val", "test"), f"Invalid CTC split: {split}"
    candidates = [
        os.path.join(root_dir, "data", "E-Braille-Sign", "ctc_labels", f"{split}.txt"),
        os.path.join(root_dir, "splits", f"ctc_{split}.txt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not locate CTC split manifest for {split!r}: checked {candidates}")


def load_vocab62(root_dir=None):
    candidates = []
    if root_dir:
        candidates.extend([
            os.path.join(root_dir, "src", "models", "vocab62.json"),
            os.path.join(root_dir, "data", "E-Braille-Sign", "ctc_labels", "vocab62.json"),
        ])
    curr = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(curr, "..", "models", "vocab62.json"))
    for p in candidates:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            c2i = data.get("char2idx", {})
            i2c = {int(k): v for k, v in data.get("idx2char", {}).items()}
            return c2i, i2c
    raise FileNotFoundError("Could not locate vocab62.json")


def _compute_border_mean_rgb(img_pil: Image.Image):
    arr = np.asarray(img_pil, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return (128, 128, 128)
    top = arr[0, :, :]
    bottom = arr[-1, :, :]
    left = arr[:, 0, :]
    right = arr[:, -1, :]
    border = np.concatenate([top, bottom, left, right], axis=0)
    mean_rgb = np.clip(np.round(border.mean(axis=0)), 0, 255).astype(np.uint8)
    return (int(mean_rgb[0]), int(mean_rgb[1]), int(mean_rgb[2]))


class AspectRatioPadResize:
    """
    Resize image to fixed target_h preserving aspect ratio (clamped to max_w),
    then right-pad on a canvas of size (max_w, target_h) using the 1-px border mean RGB.
    """

    def __init__(self, target_h: int = 32, max_w: int = 384):
        self.target_h = target_h
        self.max_w = max_w

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = max(8, min(self.max_w, int(round(w * self.target_h / max(h, 1)))))
        fill_rgb = _compute_border_mean_rgb(img)
        resized = img.resize((new_w, self.target_h), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.max_w, self.target_h), fill_rgb)
        canvas.paste(resized, (0, 0))
        return canvas


class AspectRatioZeroPadResize:
    """
    Resize image to fixed target_h preserving aspect ratio (clamped to max_w),
    then right-pad on a canvas of size (max_w, target_h) using pure black (0, 0, 0).
    """

    def __init__(self, target_h: int = 32, max_w: int = 384):
        self.target_h = target_h
        self.max_w = max_w

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        new_w = max(8, min(self.max_w, int(round(w * self.target_h / max(h, 1)))))
        resized = img.resize((new_w, self.target_h), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.max_w, self.target_h), (0, 0, 0))
        canvas.paste(resized, (0, 0))
        return canvas


class RandomBorderPad:
    """Apply small 0-3px border padding with probability p using border-mean color."""

    def __init__(self, max_pad: int = 3, p: float = 0.5):
        self.max_pad = max_pad
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        pad_l = random.randint(0, self.max_pad)
        pad_t = random.randint(0, self.max_pad)
        pad_r = random.randint(0, self.max_pad)
        pad_b = random.randint(0, self.max_pad)
        if pad_l == 0 and pad_t == 0 and pad_r == 0 and pad_b == 0:
            return img
        fill_rgb = _compute_border_mean_rgb(img)
        return ImageOps.expand(img, border=(pad_l, pad_t, pad_r, pad_b), fill=fill_rgb)


class AddGaussianNoise:
    """Add mild Gaussian noise on [0, 1] tensor."""

    def __init__(self, std: float = 0.02, p: float = 0.3):
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


VALID_GEOM_MODES = ("stretch", "stretch_384", "aspect_pad", "aspect_pad_zero")


def make_geom_op(geom_mode: str):
    if geom_mode not in VALID_GEOM_MODES:
        raise ValueError(f"Unknown geom_mode: {geom_mode}")
    if geom_mode == "stretch":
        return transforms.Resize((32, 128), interpolation=transforms.InterpolationMode.BICUBIC)
    elif geom_mode == "stretch_384":
        return transforms.Resize((32, 384), interpolation=transforms.InterpolationMode.BICUBIC)
    elif geom_mode == "aspect_pad":
        return AspectRatioPadResize(target_h=32, max_w=384)
    else:
        return AspectRatioZeroPadResize(target_h=32, max_w=384)


def make_transform(geom_mode: str, is_train: bool = False):
    if geom_mode not in VALID_GEOM_MODES:
        raise ValueError(f"Unknown geom_mode: {geom_mode}")

    ops = []
    if is_train:
        ops.append(RandomBorderPad(max_pad=3, p=0.5))
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1))

    ops.append(make_geom_op(geom_mode))

    ops.append(transforms.ToTensor())
    if is_train:
        ops.append(AddGaussianNoise(std=0.02, p=0.3))
    ops.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    return transforms.Compose(ops)


class BrailleCropBenchmarkDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        source: str,
        split: str,
        geom_mode: str,
        target_mode: str,
        is_train: bool = False,
        data_dir: str = None,
    ):
        assert source in ("synthetic", "real"), f"Invalid source: {source}"
        assert geom_mode in VALID_GEOM_MODES, f"Invalid geom_mode: {geom_mode}"
        assert target_mode in ("english_62", "braille_cell_65"), f"Invalid target_mode: {target_mode}"

        self.root_dir = os.path.abspath(root_dir)
        self.data_dir = os.path.abspath(data_dir) if data_dir else os.path.join(self.root_dir, "data", "E-Braille-Sign")
        self.source = source
        self.split = split
        self.geom_mode = geom_mode
        self.target_mode = target_mode
        self.is_train = is_train
        self.transform = make_transform(geom_mode, is_train=is_train)

        self.char2idx, self.idx2char = load_vocab62(self.root_dir)
        self.samples = []
        self._load_samples()

    def _encode_target(self, eng_text: str, braille_raw: str):
        if self.target_mode == "english_62":
            filtered = "".join(c for c in eng_text.strip() if c in self.char2idx)
            if not filtered:
                filtered = "".join(c for c in eng_text.strip().lower() if c in self.char2idx)
            indices = [self.char2idx[c] for c in filtered]
            return filtered, indices
        else:
            cleaned = clean_braille_cells(braille_raw)
            indices = [CELL2IDX[c] for c in cleaned if c in CELL2IDX]
            return cleaned, indices

    def _load_samples(self):
        eb_dir = self.data_dir
        if self.source == "synthetic":
            assert self.split in ("train", "val"), f"Synthetic split must be train or val, got {self.split}"
            lbl_path = os.path.join(eb_dir, "synthetic", "labels.txt")
            prefix = f"images/{self.split}/"
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    rel_p, eng_text, braille_raw = parts[0], parts[1], parts[2]
                    if not rel_p.startswith(prefix):
                        continue
                    abs_p = os.path.join(eb_dir, "synthetic", rel_p)
                    if not os.path.exists(abs_p):
                        raise FileNotFoundError(f"Missing synthetic image: {abs_p}")
                    target_str, indices = self._encode_target(eng_text, braille_raw)
                    if len(indices) == 0:
                        continue
                    self.samples.append((abs_p, indices, target_str, eng_text.strip(), clean_braille_cells(braille_raw), os.path.basename(abs_p)))
        else:
            assert self.split in ("train", "val", "test"), f"Real split must be train/val/test, got {self.split}"
            split_txt = resolve_ctc_split_file(self.root_dir, self.split)
            fallback_dir = os.path.join(eb_dir, "braille_crops", self.split)
            with open(split_txt, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    if not line:
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        raise ValueError(f"Expected >= 3 TSV columns in {split_txt}, got: {line!r}")
                    rel_p, eng_text, braille_raw = parts[0], parts[1], parts[2]
                    abs_p = os.path.join(eb_dir, rel_p)
                    if not os.path.exists(abs_p):
                        abs_p = os.path.join(fallback_dir, os.path.basename(rel_p))
                    if not os.path.exists(abs_p):
                        raise FileNotFoundError(f"Missing real crop image: {rel_p}")
                    target_str, indices = self._encode_target(eng_text, braille_raw)
                    if self.split == "test":
                        assert len(indices) > 0, f"Test sample {rel_p} produced empty target in mode {self.target_mode}"
                    elif len(indices) == 0:
                        continue
                    self.samples.append((abs_p, indices, target_str, eng_text.strip(), clean_braille_cells(braille_raw), os.path.basename(rel_p)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        abs_p, indices, target_str, eng_gt, braille_gt, fname = self.samples[idx]
        with Image.open(abs_p) as im:
            img_rgb = im.convert("RGB")
        img_t = self.transform(img_rgb)
        target_t = torch.tensor(indices, dtype=torch.long)
        return img_t, target_t, target_str, eng_gt, braille_gt, fname


def build_ram_cached_synthetic_tensors(ds: BrailleCropBenchmarkDataset, max_workers: int = 8) -> torch.Tensor:
    """
    Pre-resize all images of a deterministic (is_train=False) dataset into a uint8 tensor
    of shape (N, 3, 32, W) in RAM using ThreadPoolExecutor.
    """
    from concurrent.futures import ThreadPoolExecutor

    assert not ds.is_train, "RAM caching is intended only for deterministic (is_train=False) datasets"
    geom_op = make_geom_op(ds.geom_mode)
    n = len(ds.samples)
    paths = [s[0] for s in ds.samples]

    def _load_one(abs_p: str) -> torch.Tensor:
        with Image.open(abs_p) as im:
            img_rgb = im.convert("RGB")
        resized = geom_op(img_rgb)
        arr = np.asarray(resized, dtype=np.uint8).copy()
        return torch.from_numpy(arr).permute(2, 0, 1)

    if n == 0:
        w = 128 if ds.geom_mode == "stretch" else 384
        return torch.empty((0, 3, 32, w), dtype=torch.uint8)

    first = _load_one(paths[0])
    out = torch.empty((n, first.size(0), first.size(1), first.size(2)), dtype=torch.uint8)
    out[0] = first
    if n > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for idx, tensor in enumerate(ex.map(_load_one, paths[1:]), start=1):
                out[idx] = tensor
    return out


class InMemoryCachedDataset(Dataset):
    """
    Bit-exact RAM-cached wrapper around BrailleCropBenchmarkDataset (for source='synthetic', is_train=False).
    Applies exact ImageNet normalization matching ToTensor() + Normalize().
    """

    def __init__(self, base_ds: BrailleCropBenchmarkDataset, cached_u8: torch.Tensor):
        assert len(base_ds) == cached_u8.size(0)
        self.base_ds = base_ds
        self.cached_u8 = cached_u8
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        _, indices, target_str, eng_gt, braille_gt, fname = self.base_ds.samples[idx]
        img_t = (self.cached_u8[idx].float().div(255.0) - self.mean) / self.std
        target_t = torch.tensor(indices, dtype=torch.long)
        return img_t, target_t, target_str, eng_gt, braille_gt, fname


def collate_fn_route_b(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)
    target_strs = [b[2] for b in batch]
    english_gts = [b[3] for b in batch]
    braille_gts = [b[4] for b in batch]
    filenames = [b[5] for b in batch]
    return imgs, targets_concat, target_lengths, target_strs, english_gts, braille_gts, filenames
