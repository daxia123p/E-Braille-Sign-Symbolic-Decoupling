#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
E-Braille-Sign 英文 Grade 1 盲文数据合成脚本：
1. 从 resources/ebsign_collection_words.txt 读取词表，并生成数字与短语扩展词；
2. 将英文字词转换为 Grade 1 Braille Unicode 字符串；
3. 使用 PIL 绘制 3D 浮雕效果的盲文点阵线状图像 (braille-only crop)；
4. 施加多种自然场景扰动：模糊、噪点、透视变换、暗光、投影、质感背景、局部遮挡和尺度缩放；
5. 自动分配训练集与验证集，并生成 labels.txt 与 generation_config.json。
"""

import os
import sys
import argparse
import random
import json
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance

# 导入 UEB-2024 Grade 1 编码器
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
from utils.ueb_translator import english_to_braille

def parse_args():
    parser = argparse.ArgumentParser(description="生成合成的英文 Grade 1 盲文数据集")
    parser.add_argument("--output_root", type=str, default="data/E-Braille-Sign/synthetic",
                        help="输出合成数据的根目录")
    parser.add_argument("--num_train", type=int, default=20000,
                        help="生成训练集样本数量")
    parser.add_argument("--num_val", type=int, default=2000,
                        help="生成验证集样本数量")
    parser.add_argument("--wordlist", type=str, default="resources/ebsign_collection_words.txt",
                        help="基础词表路径")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机数种子")
    return parser.parse_args()

def generate_vocab(wordlist_path):
    """
    加载基础词表，并混合生成数字、短语和复合词汇
    """
    base_words = []
    if os.path.exists(wordlist_path):
        with open(wordlist_path, 'r', encoding='utf-8') as f:
            base_words = [line.strip() for line in f if line.strip()]
    else:
        # 兜底词表
        base_words = ["exit", "entrance", "office", "room", "restroom", "toilet", "men", "women"]

    # 扩展词汇
    vocab = list(base_words)
    
    # 增加房间号、楼层号扩展
    for _ in range(500):
        room_num = random.randint(1, 999)
        vocab.append(f"room {room_num}")
        vocab.append(f"ROOM {room_num}")
        
    for _ in range(200):
        floor_num = random.randint(1, 10)
        vocab.append(f"floor {floor_num}")
        vocab.append(f"{floor_num}f")
        vocab.append(f"{floor_num}F")
        vocab.append(f"{floor_num}rd floor" if floor_num == 3 else f"{floor_num}th floor")

    # 复合词
    locations = ["school", "medical", "library", "reception", "first aid", "canteen", "cafe"]
    
    for _ in range(500):
        w1 = random.choice(locations)
        w2 = random.choice(base_words)
        if len(w1) + len(w2) < 20:
            vocab.append(f"{w1} {w2}")
            
    # 确定性排序去重
    vocab = sorted(set(vocab))
    return vocab

def draw_3d_dot(draw, cx, cy, r, dot_color, bg_color):
    """
    在 (cx, cy) 绘制一个 3D 凸起效果的圆点。
    利用稍微偏移的阴影和高光来实现立体感。
    """
    shadow_color = tuple(max(0, c - 60) for c in bg_color)
    highlight_color = tuple(min(255, c + 60) for c in bg_color)
    
    # 1. 绘制阴影 (向右下偏移 1px)
    draw.ellipse([cx - r + 1, cy - r + 1, cx + r + 1, cy + r + 1], fill=shadow_color)
    # 2. 绘制高光 (向左上偏移 1px)
    draw.ellipse([cx - r - 1, cy - r - 1, cx + r - 1, cy + r - 1], fill=highlight_color)
    # 3. 绘制主圆点
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=dot_color)

def render_braille_image(braille_str, bg_color, dot_color):
    """
    根据盲文 Unicode 编码绘制盲文 crop 图
    """
    dot_radius = random.randint(2, 3)
    dot_spacing_x = random.randint(6, 8)
    dot_spacing_y = random.randint(6, 8)
    cell_spacing = random.randint(18, 22)
    margin_x = random.randint(12, 16)
    margin_y = random.randint(10, 14)

    cell_h = 2 * dot_radius + 2 * dot_spacing_y
    
    img_w = 2 * margin_x + len(braille_str) * cell_spacing
    img_h = 2 * margin_y + cell_h
    
    # 创建底图
    img = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(img)
    
    for c_idx, char in enumerate(braille_str):
        code = ord(char)
        # Unicode 盲文范围从 U+2800 到 U+283F (6点盲文)
        if 0x2800 <= code <= 0x283F or char == ' ' or char == '⠀':
            if char == ' ' or char == '⠀':
                mask = 0
            else:
                mask = code - 0x2800
                
            # 6点定位：列 0 (左), 列 1 (右)；行 0 (上), 行 1 (中), 行 2 (下)
            # bit 0: dot 1 (col 0, row 0)
            # bit 1: dot 2 (col 0, row 1)
            # bit 2: dot 3 (col 0, row 2)
            # bit 3: dot 4 (col 1, row 0)
            # bit 4: dot 5 (col 1, row 1)
            # bit 5: dot 6 (col 1, row 2)
            dot_positions = [
                (0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04),
                (1, 0, 0x08), (1, 1, 0x10), (1, 2, 0x20)
            ]
            
            cell_x_start = margin_x + c_idx * cell_spacing
            
            for col, row, bit_mask in dot_positions:
                if mask & bit_mask:
                    cx = cell_x_start + col * dot_spacing_x + dot_radius
                    cy = margin_y + row * dot_spacing_y + dot_radius
                    draw_3d_dot(draw, cx, cy, dot_radius, dot_color, bg_color)
                    
    return img

def apply_distortions(img, bg_color):
    """
    应用自然场景扰动
    """
    # 1. 尺度缩放与随机裁剪
    w, h = img.size
    scale = random.uniform(0.8, 1.2)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    
    # 2. 噪点扰动 (Gaussian Noise)
    # 利用像素通道直接加噪
    pixels = img.load()
    noise_level = random.randint(0, 15)
    if noise_level > 0:
        for x in range(img.size[0]):
            for y in range(img.size[1]):
                r, g, b = pixels[x, y]
                noise = random.randint(-noise_level, noise_level)
                pixels[x, y] = (
                    max(0, min(255, r + noise)),
                    max(0, min(255, g + noise)),
                    max(0, min(255, b + noise))
                )

    # 3. 暗光与对比度 (Low light)
    if random.random() < 0.4:
        enhancer = ImageEnhance.Brightness(img)
        img = enhancer.enhance(random.uniform(0.4, 0.8))
    if random.random() < 0.4:
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(random.uniform(0.6, 1.2))

    # 4. 阴影叠加 (Shadow)
    if random.random() < 0.3:
        # 在图像上绘制一个半透明多边形阴影
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw_overlay = ImageDraw.Draw(overlay)
        # 随机切割线
        sh_w, sh_h = img.size
        p1 = (0, random.randint(0, sh_h))
        p2 = (sh_w, random.randint(0, sh_h))
        p3 = (sh_w, sh_h)
        p4 = (0, sh_h)
        draw_overlay.polygon([p1, p2, p3, p4], fill=(0, 0, 0, random.randint(40, 100)))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")

    # 5. 局部遮挡 (Occlusion)
    if random.random() < 0.2:
        draw = ImageDraw.Draw(img)
        # 随机画一两个黑色/灰色细小矩形或划痕
        max_ox = max(0, img.size[0] - 10)
        max_oy = max(0, img.size[1] - 10)
        for _ in range(random.randint(1, 2)):
            ox = random.randint(0, max_ox)
            oy = random.randint(0, max_oy)
            ow = random.randint(2, 6)
            oh = random.randint(5, 15)
            draw.rectangle([ox, oy, ox + ow, oy + oh], fill=(20, 20, 20))

    # 6. 模糊 (Blur)
    if random.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
        
    # 7. 透视变换 (Perspective Transform)
    if random.random() < 0.3:
        width, height = img.size
        # 随机位移
        dx = random.randint(2, 5)
        dy = random.randint(2, 4)
        coeffs = (
            1.0, 0.0, random.uniform(-dx, dx),
            0.0, 1.0, random.uniform(-dy, dy),
            random.uniform(-0.001, 0.001), random.uniform(-0.001, 0.001)
        )
        img = img.transform((width, height), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR, fillcolor=bg_color)

    return img

def main():
    args = parse_args()
    random.seed(args.seed)

    print(f"开始生成合成盲文数据，保存目录: {args.output_root}")
    vocab = generate_vocab(args.wordlist)
    print(f"词汇表加载完成，包含基础和派生词共计: {len(vocab)}")

    os.makedirs(os.path.join(args.output_root, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(args.output_root, "images", "val"), exist_ok=True)

    labels_file_path = os.path.join(args.output_root, "labels.txt")
    
    # 常见盲文标牌配色方案 (背景色, 前景色/点颜色)
    sign_color_schemes = [
        ((30, 80, 150), (220, 220, 220)),   # 蓝色背景，白字
        ((20, 100, 60), (220, 220, 220)),   # 绿色背景，白字
        ((50, 50, 50), (240, 240, 240)),     # 深灰背景，白字
        ((120, 30, 30), (230, 230, 230)),    # 红褐色背景，白字
        ((230, 230, 230), (40, 40, 40)),     # 浅灰背景，黑字
        ((20, 20, 20), (200, 200, 200))      # 黑色背景，白字
    ]

    records = []

    # 准备生成列表
    # 为保证词汇覆盖均衡，使用循环采样
    total_images_needed = args.num_train + args.num_val
    train_indices = set(random.sample(range(total_images_needed), args.num_train))

    for i in range(total_images_needed):
        split = "train" if i in train_indices else "val"
        
        # 随机选一个词
        text = random.choice(vocab)
        braille = english_to_braille(text)
        
        # 如果转换为空（罕见情况，字符都不支持），使用 exit 兜底
        if not braille:
            text = "exit"
            braille = english_to_braille(text)
            
        # 选择配色方案
        bg_col, dot_col = random.choice(sign_color_schemes)
        
        # 渲染底图
        img = render_braille_image(braille, bg_col, dot_col)
        # 添加扰动
        img = apply_distortions(img, bg_col)
        
        # 存储图片
        img_name = f"syn_{i:06d}.jpg"
        img_dest_path = os.path.join(args.output_root, "images", split, img_name)
        img.save(img_dest_path, quality=90)
        
        # 记录标签
        # 格式: relative/path/to/crop.jpg \t english_text \t braille_cells \t content_type \t sign_type
        # 判断 content_type 与 sign_type
        c_type = "word"
        if " " in text:
            c_type = "phrase"
        if any(c.isdigit() for c in text):
            c_type = "number"
            
        s_type = "other"
        for st in ["restroom", "toilet", "elevator", "stairs", "room", "floor", "office"]:
            if st in text.lower():
                s_type = st
                break

        rel_path = f"images/{split}/{img_name}"
        records.append(f"{rel_path}\t{text}\t{braille}\t{c_type}\t{s_type}")

        if (i + 1) % 2000 == 0:
            print(f"进度: 已生成 {i + 1}/{total_images_needed} 张图像...")

    # 保存标签
    with open(labels_file_path, 'w', encoding='utf-8', newline='\n') as f:
        for rec in records:
            f.write(rec + "\n")
    print(f"成功保存合成数据标签至: {labels_file_path}")

    # 保存生成参数
    config_path = os.path.join(args.output_root, "generation_config.json")
    config_data = {
        "num_train": args.num_train,
        "num_val": args.num_val,
        "seed": args.seed,
        "dot_render": {
            "mode": "3d_embossed_rendering",
            "dot_radius_range": [2, 3],
            "dot_spacing_x_range": [6, 8],
            "dot_spacing_y_range": [6, 8]
        },
        "perturbations": [
            "random_scale", "gaussian_noise", "brightness_contrast_adjustment",
            "semi_transparent_shadow", "occlusion_rectangles", "gaussian_blur",
            "perspective_transformation"
        ]
    }
    with open(config_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(config_data, f, indent=4, ensure_ascii=False)
    print(f"成功保存合成配置参数至: {config_path}")

if __name__ == "__main__":
    main()
