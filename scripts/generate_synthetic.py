"""Generate synthetic Indian-ID-style cards with ground-truth labels.

Everything here is FAKE: random names, random numbers (Aadhaar-style numbers
carry a valid Verhoeff digit so detectors can be tested), and every card has a
"SYNTHETIC SAMPLE" footer. No real person's data is used.

Usage:
    python scripts/generate_synthetic.py --count 500 --out data/synthetic --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import string
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from idguard.validators import verhoeff_check_digit  # noqa: E402

try:  # Faker is optional; a tiny built-in list is used if it is missing.
    from faker import Faker

    _FAKER = Faker("en_IN")
except Exception:  # pragma: no cover
    _FAKER = None

_FIRST = ["Aarav", "Riya", "Soumik", "Ananya", "Rahul", "Priya", "Arjun", "Sneha",
          "Debashis", "Moumita", "Vikram", "Pooja", "Subham", "Ishita", "Imran", "Kavya"]
_LAST = ["Das", "Sharma", "Banerjee", "Singh", "Roy", "Patel", "Mukherjee", "Gupta",
         "Ghosh", "Khan", "Chatterjee", "Verma", "Pradhan", "Mondal", "Iyer", "Nair"]
_CITY = ["Kolkata", "Howrah", "Siliguri", "Durgapur", "Pune", "Jaipur", "Lucknow", "Chennai"]

FONT_CANDIDATES_REGULAR = [
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
FONT_CANDIDATES_BOLD = [
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]

CARD_W, CARD_H = 856, 540
CANVAS_W, CANVAS_H = 1000, 700
NOISE_LEVELS = ("clean", "medium", "hard")


# ----------------------------------------------------------------- fake data
def fake_name(rng: random.Random) -> str:
    if _FAKER is not None:
        _FAKER.seed_instance(rng.randrange(10**9))
        return _FAKER.name().upper() if rng.random() < 0.5 else _FAKER.name()
    return f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"


def fake_dob(rng: random.Random) -> str:
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1970, 2005)}"


def fake_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + "".join(rng.choices(string.digits, k=10))
    num = body + verhoeff_check_digit(body)
    return f"{num[:4]} {num[4:8]} {num[8:]}"


def fake_pan(rng: random.Random, surname_initial: str) -> str:
    letters = string.ascii_uppercase
    return ("".join(rng.choices(letters, k=3)) + "P" + surname_initial
            + "".join(rng.choices(string.digits, k=4)) + rng.choice(letters))


def fake_phone(rng: random.Random) -> str:
    return str(rng.randint(6, 9)) + "".join(rng.choices(string.digits, k=9))


# --------------------------------------------------------------------- fonts
def load_font(candidates: list[str], size: int, override: str | None = None):
    for path in ([override] if override else []) + candidates:
        if path and Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


@dataclass
class Fonts:
    reg: str | None = None
    bold: str | None = None

    def r(self, size):
        return load_font(FONT_CANDIDATES_REGULAR, size, self.reg)

    def b(self, size):
        return load_font(FONT_CANDIDATES_BOLD, size, self.bold)


# ------------------------------------------------------------------ drawing
def draw_value(draw, labels, field, text, xy, font, fill=(20, 20, 20)):
    """Draw text and record its bounding box as ground truth for `field`."""
    draw.text(xy, text, font=font, fill=fill)
    x0, y0, x1, y1 = draw.textbbox(xy, text, font=font)
    labels.append({"field": field, "value": text, "box": [x0, y0, x1, y1]})


def fake_qr(draw, box, rng):
    x0, y0, x1, y1 = box
    n = 25
    cell = (x1 - x0) // n
    draw.rectangle(box, fill="white", outline="black")
    for i in range(n):
        for j in range(n):
            if rng.random() < 0.5:
                draw.rectangle([x0 + i * cell, y0 + j * cell,
                                x0 + (i + 1) * cell - 1, y0 + (j + 1) * cell - 1], fill="black")
    for cx, cy in ((x0, y0), (x1 - 7 * cell, y0), (x0, y1 - 7 * cell)):
        draw.rectangle([cx, cy, cx + 7 * cell, cy + 7 * cell], fill="white", outline="black")
        draw.rectangle([cx + cell, cy + cell, cx + 6 * cell, cy + 6 * cell], fill="black")
    labels_box = [x0, y0, x1, y1]
    return labels_box


def fake_photo(draw, box):
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(190, 190, 195), outline=(90, 90, 90), width=2)
    cx = (x0 + x1) // 2
    draw.ellipse([cx - 40, y0 + 25, cx + 40, y0 + 105], fill=(130, 130, 140))
    draw.ellipse([cx - 75, y0 + 120, cx + 75, y1 + 80], fill=(130, 130, 140))


def draw_aadhaar_card(rng, fonts):
    img = Image.new("RGB", (CARD_W, CARD_H), (252, 250, 244))
    d = ImageDraw.Draw(img)
    labels = []
    d.rectangle([0, 0, CARD_W, 70], fill=(235, 120, 40))
    d.text((24, 18), "Government of India (SAMPLE)", font=fonts.b(30), fill="white")
    name, dob = fake_name(rng), fake_dob(rng)
    gender = rng.choice(["Male", "Female"])
    fake_photo(d, [30, 110, 230, 350])
    draw_value(d, labels, "name", name, (270, 120), fonts.b(36))
    d.text((270, 185), "DOB:", font=fonts.r(30), fill=(60, 60, 60))
    draw_value(d, labels, "dob", dob, (360, 185), fonts.r(30))
    d.text((270, 235), gender, font=fonts.r(30), fill=(60, 60, 60))
    if rng.random() < 0.4:
        d.text((270, 285), "Mobile:", font=fonts.r(28), fill=(60, 60, 60))
        draw_value(d, labels, "phone", fake_phone(rng), (400, 285), fonts.r(28))
    qr_box = [620, 100, 800, 280]
    fake_qr(d, qr_box, rng)
    labels.append({"field": "qr", "value": "", "box": qr_box})
    labels.append({"field": "photo", "value": "", "box": [30, 110, 230, 350]})
    draw_value(d, labels, "aadhaar", fake_aadhaar(rng), (230, 400), fonts.b(54))
    d.line([0, 485, CARD_W, 485], fill=(235, 120, 40), width=3)
    d.text((24, 500), "SYNTHETIC SAMPLE - NOT A REAL DOCUMENT", font=fonts.r(20), fill=(120, 120, 120))
    return img, labels


def draw_pan_card(rng, fonts):
    img = Image.new("RGB", (CARD_W, CARD_H), (214, 232, 244))
    d = ImageDraw.Draw(img)
    labels = []
    d.text((24, 16), "INCOME TAX DEPARTMENT (SAMPLE)", font=fonts.b(30), fill=(30, 50, 110))
    name = fake_name(rng).upper()
    father = fake_name(rng).upper()
    d.text((30, 95), "Permanent Account Number", font=fonts.r(24), fill=(60, 60, 60))
    pan = fake_pan(rng, name.split()[-1][0])
    draw_value(d, labels, "pan", pan, (30, 130), fonts.b(52))
    d.text((30, 220), "Name", font=fonts.r(22), fill=(60, 60, 60))
    draw_value(d, labels, "name", name, (30, 250), fonts.b(34))
    d.text((30, 310), "Father's Name", font=fonts.r(22), fill=(60, 60, 60))
    d.text((30, 340), father, font=fonts.b(34), fill=(20, 20, 20))
    d.text((30, 400), "Date of Birth", font=fonts.r(22), fill=(60, 60, 60))
    draw_value(d, labels, "dob", fake_dob(rng), (30, 430), fonts.b(32))
    fake_photo(d, [600, 120, 800, 360])
    labels.append({"field": "photo", "value": "", "box": [600, 120, 800, 360]})
    d.text((24, 505), "SYNTHETIC SAMPLE - NOT A REAL DOCUMENT", font=fonts.r(20), fill=(100, 100, 100))
    return img, labels


# ------------------------------------------------------------ augmentation
def place_on_canvas(card: Image.Image, rng: random.Random):
    bg = tuple(rng.randint(60, 200) for _ in range(3))
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), bg)
    ox = (CANVAS_W - CARD_W) // 2 + rng.randint(-40, 40)
    oy = (CANVAS_H - CARD_H) // 2 + rng.randint(-40, 40)
    canvas.paste(card, (ox, oy))
    return canvas, ox, oy


def augment(canvas: Image.Image, labels, ox, oy, level: str, rng: random.Random):
    """Apply rotation / blur / noise. Boxes are transformed with the same matrix."""
    img = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    max_angle = {"clean": 0, "medium": 6, "hard": 14}[level]
    angle = rng.uniform(-max_angle, max_angle)
    scale = 1.0 if level == "clean" else rng.uniform(0.9, 1.05)
    m = cv2.getRotationMatrix2D((CANVAS_W / 2, CANVAS_H / 2), angle, scale)
    img = cv2.warpAffine(img, m, (CANVAS_W, CANVAS_H), borderMode=cv2.BORDER_REPLICATE)

    out_labels = []
    for lab in labels:
        x0, y0, x1, y1 = lab["box"]
        pts = np.array([[x0 + ox, y0 + oy], [x1 + ox, y0 + oy],
                        [x1 + ox, y1 + oy], [x0 + ox, y1 + oy]], dtype=np.float32)
        tp = cv2.transform(pts[None, :, :], m)[0]
        out_labels.append({
            **lab,
            "box": [int(tp[:, 0].min()), int(tp[:, 1].min()),
                    int(tp[:, 0].max()), int(tp[:, 1].max())],
            "polygon": [[int(x), int(y)] for x, y in tp],
        })

    if level in ("medium", "hard"):
        k = 3 if level == "medium" else rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
        gain = rng.uniform(0.75, 1.15) if level == "medium" else rng.uniform(0.55, 1.2)
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        sigma = 6 if level == "medium" else 16
        noise = np.random.default_rng(rng.randrange(10**9)).normal(0, sigma, img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    quality = {"clean": 95, "medium": 70, "hard": 40}[level]
    return img, out_labels, quality, round(angle, 2)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--font", default=None, help="path to a regular .ttf font")
    ap.add_argument("--font-bold", default=None, help="path to a bold .ttf font")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    fonts = Fonts(args.font, args.font_bold)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    records = []

    for i in range(args.count):
        kind = rng.choice(["aadhaar", "pan"])
        level = NOISE_LEVELS[i % 3]
        card, labels = (draw_aadhaar_card if kind == "aadhaar" else draw_pan_card)(rng, fonts)
        canvas, ox, oy = place_on_canvas(card, rng)
        img, labels, quality, angle = augment(canvas, labels, ox, oy, level, rng)
        fname = f"{i:04d}_{kind}_{level}.jpg"
        cv2.imwrite(str(out / "images" / fname), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        records.append({"file": f"images/{fname}", "doc_type": kind,
                        "noise": level, "angle": angle, "labels": labels})

    (out / "labels.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} images + labels.json to {out}")


if __name__ == "__main__":
    main()