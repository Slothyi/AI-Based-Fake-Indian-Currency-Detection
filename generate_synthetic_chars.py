# generate_synthetic_chars.py
# Generates synthetic images for characters 0-9 and A-Z using PIL fonts and augments them.
# Output structure: dataset_chars/synthetic/<label>/<img>.png

import os
import random
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw, ImageFilter
import numpy as np
from PIL import ImageOps

OUT_DIR = Path("dataset_chars/synthetic")
CHARS = [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z")+1)]
IMG_SIZE = (32, 32)  # recommended small size for character CNN
SAMPLES_PER_CHAR = 1200  # tune as needed
FONTS = [
    # Common fonts; add more paths if you want
    "arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"
]

def ensure_fonts(font_list):
    # try to find available fonts on system; fallback to default PIL font
    available = []
    for f in font_list:
        try:
            ImageFont.truetype(f, 24)
            available.append(f)
        except Exception:
            continue
    if not available:
        print("No listed fonts found. Using default PIL font (lower variety).")
    return available

def random_bg_and_text(img_size):
    # background color and foreground color
    bg = tuple(np.random.randint(160, 255, size=3))
    fg = tuple(np.random.randint(0, 110, size=3))
    return bg, fg

def augment_img(img):
    # img: PIL image
    # apply random transforms (rotation, noise, blur, shift)
    if random.random() < 0.5:
        angle = random.uniform(-25, 25)
        img = img.rotate(angle, expand=False, fillcolor=(255,255,255))
    if random.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,1.2)))
    # add noise
    arr = np.array(img).astype(np.uint8)
    if random.random() < 0.35:
        noise = np.random.normal(0, 10, arr.shape).astype(np.int16)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    return img

def center_char_draw(draw, char, font, img_size, fg):
    # textbbox returns (left, top, right, bottom)
    bbox = draw.textbbox((0, 0), char, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    x = (img_size[0] - w) // 2 + random.randint(-2, 2)
    y = (img_size[1] - h) // 2 + random.randint(-2, 2)

    draw.text((x, y), char, font=font, fill=fg)

def generate():
    fonts = ensure_fonts(FONTS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ch in CHARS:
        class_dir = OUT_DIR / ch
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(SAMPLES_PER_CHAR):
            bg, fg = random_bg_and_text(IMG_SIZE)
            img = Image.new("RGB", IMG_SIZE, color=bg)
            draw = ImageDraw.Draw(img)

            # pick random font size and font
            font_path = random.choice(fonts) if fonts else None
            font_size = random.randint(18, 26)
            try:
                font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
            except Exception:
                font = ImageFont.load_default()

            center_char_draw(draw, ch, font, IMG_SIZE, fg)

            # add speckles / small lines sometimes to mimic printing imperfections
            if random.random() < 0.2:
                for _ in range(random.randint(1,3)):
                    x1 = random.randint(0, IMG_SIZE[0]-1)
                    y1 = random.randint(0, IMG_SIZE[1]-1)
                    x2 = x1 + random.randint(-3,3)
                    y2 = y1 + random.randint(-3,3)
                    draw.line((x1,y1,x2,y2), fill=fg, width=1)

            # augment and convert to grayscale
            img = augment_img(img)
            img = img.convert("L")  # single channel
            # optionally invert some samples
            if random.random() < 0.05:
                img = ImageOps.invert(img)

            fname = class_dir / f"{ch}_{i:04d}.png"
            img.save(fname)

    print("Synthetic dataset generated at:", OUT_DIR)

if __name__ == "__main__":
    generate()
