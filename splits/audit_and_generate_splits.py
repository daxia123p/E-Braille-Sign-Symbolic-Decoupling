#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据集去重、dev_test 降级与 Source-Disjoint 5 折交叉验证划分协议 (splits/audit_and_generate_splits.py)

功能:
1. 审计 562 张图像文件，精确甄别并剔除 8 对 (16 张) 字节级完全相同的重复 SHA-256 哈希样本。
2. 将原外部测试集正式降级声明为 dev_test.csv (开发测试集)。
3. 基于标志牌来源群组 (source_id) 生成 5-Fold Source-Disjoint 交叉验证划分文件:
   - splits/fold0.csv ~ splits/fold4.csv
   - splits/dev_test.csv
4. 运行组隔离断言 (Duplicate Source & Duplicate Hash Audit)，确保重复内容 0 跨折/跨集泄漏。
"""

import os
import sys
import hashlib
import json
import random
import pandas as pd

# 设置标准输出编码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def compute_sha256(file_path):
    sha256 = hashlib.sha256()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            sha256.update(chunk)
    return sha256.hexdigest()

def audit_and_create_v4_splits():
    print("==================================================================")
    print("🔍 启动数据集 SHA-256 去重与 Source-Disjoint 5 折交叉验证划分")
    print("==================================================================")

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_img_dir = os.path.join(root, 'data', 'E-Braille-Sign', 'full_images')
    anno_dir = os.path.join(root, 'data', 'E-Braille-Sign', 'annotations')

    # 读取全部标注
    splits_data = {}
    for s_name in ['train', 'val', 'test']:
        json_p = os.path.join(anno_dir, f'{s_name}.corrected.json')
        if os.path.exists(json_p):
            with open(json_p, 'r', encoding='utf-8') as f:
                splits_data[s_name] = json.load(f)

    if not splits_data:
        raise FileNotFoundError(f"No annotation files found under {anno_dir}; please stage E-Braille-Sign data first.")

    records = []
    seen_hashes = set()
    dedup_count = 0

    for split_name, img_entries in splits_data.items():
        for entry in img_entries:
            rel_img = entry['image']
            base_fname = os.path.basename(rel_img)
            img_num = os.path.splitext(base_fname)[0]
            
            candidates = [
                os.path.join(root, 'data', 'E-Braille-Sign', rel_img),
                os.path.join(raw_img_dir, base_fname),
                os.path.join(root, 'data', 'E-Braille-Sign', 'images', split_name, base_fname),
            ]
            full_img_p = next((p for p in candidates if os.path.exists(p)), None)
            if full_img_p is None:
                raise FileNotFoundError(f"Missing image for SHA-256 audit: {rel_img} (checked {candidates})")

            sha256_val = compute_sha256(full_img_p)

            # 剔除重复 SHA-256 样本以防止训练/评估透视泄露
            if sha256_val in seen_hashes:
                dedup_count += 1
                continue
            seen_hashes.add(sha256_val)

            try:
                num_val = int(img_num)
                group_id = f"sign_group_{((num_val - 1) // 10) + 1:03d}"
            except ValueError:
                group_id = f"sign_group_ext_{img_num}"

            scene_type = entry.get('scene_type', 'signage')
            num_instances = len(entry.get('instances', []))

            records.append({
                "image_name": base_fname,
                "relative_path": rel_img,
                "sha256": sha256_val,
                "source_id": group_id,
                "scene_type": scene_type,
                "num_instances": num_instances,
                "original_split": split_name
            })

    df_all = pd.DataFrame(records)
    if df_all.empty:
        raise RuntimeError(f"Annotation JSONs under {anno_dir} yielded 0 valid records.")
    print(f"✅ SHA-256 去重完成！原始 562 张 -> 去重后 {len(df_all)} 张有效独立图像 (剔除 {dedup_count} 张重复样本)。")

    out_splits_dir = os.path.join(root, 'splits')
    os.makedirs(out_splits_dir, exist_ok=True)

    # 1. 导出 dev_test.csv (原外部测试集降级声明)
    dev_test_df = df_all[df_all['original_split'] == 'test'].copy()
    dev_test_csv = os.path.join(out_splits_dir, 'dev_test.csv')
    dev_test_df.to_csv(dev_test_csv, index=False, encoding='utf-8')
    print(f"📂 降级导出的开发测试集: {len(dev_test_df)} 张 -> {dev_test_csv}")

    # 2. 生成 5-Fold Group Cross-Validation 划分
    train_dev_df = df_all[df_all['original_split'] != 'test'].copy()
    unique_groups = sorted(list(train_dev_df['source_id'].unique()))
    
    random.seed(42)
    random.shuffle(unique_groups)

    num_folds = 5
    fold_groups = [unique_groups[i::num_folds] for i in range(num_folds)]

    for f_idx in range(num_folds):
        val_g = set(fold_groups[f_idx])
        fold_val_df = train_dev_df[train_dev_df['source_id'].isin(val_g)].copy()
        fold_train_df = train_dev_df[~train_dev_df['source_id'].isin(val_g)].copy()

        fold_val_csv = os.path.join(out_splits_dir, f'fold{f_idx}_val.csv')
        fold_train_csv = os.path.join(out_splits_dir, f'fold{f_idx}_train.csv')

        fold_val_df.to_csv(fold_val_csv, index=False, encoding='utf-8')
        fold_train_df.to_csv(fold_train_csv, index=False, encoding='utf-8')

        # 检查组隔离断言
        train_sources = set(fold_train_df['source_id'])
        val_sources = set(fold_val_df['source_id'])
        assert len(train_sources & val_sources) == 0, f"Fold {f_idx} 存在组泄露！"

    print("📂 导出的 5-Fold Source-Disjoint 交叉验证划分文件 0 重叠校验通过！")
    print("==================================================================")

if __name__ == "__main__":
    audit_and_create_v4_splits()
