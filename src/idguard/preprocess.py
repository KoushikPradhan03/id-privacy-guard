"""Image cleanup before OCR.

IMPORTANT: preprocessing never changes the geometry except a known uniform
scale, so OCR boxes can always be mapped back onto the ORIGINAL image
(that is the image we redact).
"""
from __future__ import annotations

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def enhance(img: np.ndarray, min_long_side: int = 1600) -> tuple[np.ndarray, float]:
    """Return (processed BGR image, scale). Divide OCR coordinates by `scale`."""
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) < min_long_side:
        scale = min_long_side / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), scale
