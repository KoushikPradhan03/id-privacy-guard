"""Purpose watermark: a tiled, diagonal, semi-transparent text over the whole
document. Because it covers everything, it cannot be cropped out, and the copy
is visibly 'only for X'."""
from __future__ import annotations

import datetime as _dt

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONTS = ["C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]


def stamp_text(purpose: str, date: _dt.date | None = None) -> str:
    date = date or _dt.date.today()
    return f"FOR {purpose.upper()} ONLY - {date:%d %b %Y}"


def _font(size: int):
    from pathlib import Path
    for p in _FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def stamp_image(img_bgr: np.ndarray, text: str, opacity: float = 0.30, angle: float = 30.0) -> np.ndarray:
    """Return a copy of `img_bgr` with `text` tiled diagonally over it."""
    h, w = img_bgr.shape[:2]
    size = max(14, int(min(h, w) / 22))
    font = _font(size)
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    tw = int(probe.textlength(text, font=font))
    step_x, step_y = tw + size * 2, size * 4

    diag = int((w * w + h * h) ** 0.5) + tw          # big enough to survive rotation
    layer = Image.new("RGBA", (diag, diag), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    colour = (70, 70, 70, int(255 * opacity))
    for row, y in enumerate(range(0, diag, step_y)):
        for x in range(-(row % 2) * step_x // 2, diag, step_x):   # brick pattern
            d.text((x, y), text, font=font, fill=colour)
    layer = layer.rotate(angle, resample=Image.BICUBIC)
    left, top = (diag - w) // 2, (diag - h) // 2
    layer = layer.crop((left, top, left + w, top + h))

    base = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    out = Image.alpha_composite(base, layer).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
