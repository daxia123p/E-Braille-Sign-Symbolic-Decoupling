#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full-Image Cropped 62-Class English Sequence Dataset (src/dataset/braille_sequence_dataset.py).

Reads fold image lists (`txt_list_path`) together with bounding-box instance annotations
from `data/E-Braille-Sign/annotations/*.corrected.json` for 62-class English CTC training.
For pre-cropped symbolic Braille-cell benchmarks, use `src/dataset/braille_cell_dataset.py`.
"""

import os
import glob
import json
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

# 动态加载 62 类统一词表 (vocab62.json)
def load_default_vocab62():
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "models", "vocab62.json"),
        os.path.join(os.path.dirname(__file__), "..", "..", "src", "models", "vocab62.json"),
        "src/models/vocab62.json",
        os.path.join("data", "E-Braille-Sign", "ctc_labels", "vocab62.json"),
    ]
    for p in candidates:
        if os.path.exists(p):
            with open(p, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("char2idx", {}), {int(k): v for k, v in data.get("idx2char", {}).items()}
    
    # 静态兜底 62 类字典 (与 vocab62.json 100% 保持一致)
    chars = [' ', '!', ',', '-', '.', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
             'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
             'P', 'R', 'S', 'T', 'U', 'V', 'Y', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
             'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y']
    c2i = {c: i + 1 for i, c in enumerate(chars)}
    i2c = {i + 1: c for i, c in enumerate(chars)}
    return c2i, i2c

CHAR2IDX, IDX2CHAR = load_default_vocab62()
NUM_CLASSES = len(CHAR2IDX) + 1  # 62 (包含 blank_index = 0)

transform_crop = transforms.Compose([
    transforms.Resize((32, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class BrailleSequenceDataset(Dataset):
    def __init__(self, root_dir, txt_list_path=None):
        self.root_dir = root_dir
        self.samples = []
        self.image_paths = []

        if txt_list_path is not None:
            if not os.path.exists(txt_list_path):
                raise FileNotFoundError(f"Split list file not found: {txt_list_path}")
            with open(txt_list_path, 'r', encoding='utf-8') as f:
                for line in f:
                    rel_p = line.strip()
                    if rel_p:
                        self.image_paths.append(rel_p)
        else:
            # 默认兜底读取数据集中所有图像
            img_glob = glob.glob(os.path.join(root_dir, "data", "E-Braille-Sign", "images", "**", "*.jpg"), recursive=True)
            self.image_paths = [os.path.relpath(p, root_dir) for p in img_glob]

        anno_candidates = [
            os.path.join(root_dir, "data", "E-Braille-Sign", "annotations"),
        ]
        anno_dir = None
        for cand in anno_candidates:
            if os.path.exists(cand):
                anno_dir = cand
                break

        gt_db = {}
        if anno_dir:
            for s in ['train', 'val', 'test']:
                p = os.path.join(anno_dir, f'{s}.corrected.json')
                if os.path.exists(p):
                    with open(p, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    for entry in data:
                        bname = os.path.basename(entry['image'])
                        insts = []
                        for inst in entry.get('instances', []):
                            raw_val = inst.get('text') if 'text' in inst else inst.get('english_text')
                            if 'bbox' in inst and raw_val:
                                bx = inst['bbox']
                                if len(bx) < 4 or bx[2] <= bx[0] or bx[3] <= bx[1]:
                                    continue
                                raw_text = raw_val.strip()
                                filtered = "".join([c for c in raw_text if c in CHAR2IDX])
                                if not filtered:
                                    filtered = "".join([c for c in raw_text.lower() if c in CHAR2IDX])
                                if filtered:
                                    insts.append((bx, filtered))
                        gt_db[bname] = insts

        for rel_img_p in self.image_paths:
            abs_img_p = os.path.join(root_dir, rel_img_p)
            bname = os.path.basename(rel_img_p)
            if bname in gt_db:
                for bbox, text in gt_db[bname]:
                    self.samples.append((abs_img_p, bbox, text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_p, bbox, text = self.samples[idx]
        with Image.open(img_p) as im:
            img_pil = im.convert('RGB')
        w, h = img_pil.size

        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate cropped bbox {(x1, y1, x2, y2)} for {img_p} ({w}x{h})")
        crop_pil = img_pil.crop((x1, y1, x2, y2))

        crop_t = transform_crop(crop_pil)
        target = [CHAR2IDX[c] for c in text if c in CHAR2IDX]
        return crop_t, torch.tensor(target, dtype=torch.long), text

def collate_fn_ctc(batch):
    imgs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    texts = [item[2] for item in batch]

    imgs_t = torch.stack(imgs, dim=0)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)

    return imgs_t, targets_concat, target_lengths, texts
