"""OCR wrapper. Every engine returns the same thing: a list of text `Line`s
whose word boxes are (x0, y0, x1, y1) in ORIGINAL-image pixels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Word:
    text: str
    box: tuple[float, float, float, float]
    conf: float = 1.0


class Line:
    """Words on one text line + a joined string, so regexes can run on the
    string and matches can be mapped back to pixel boxes."""

    def __init__(self, words: list[Word]):
        self.words = words
        self.offsets: list[tuple[int, int]] = []
        pos = 0
        for i, w in enumerate(words):
            if i:
                pos += 1  # the joining space
            self.offsets.append((pos, pos + len(w.text)))
            pos += len(w.text)
        self.text = " ".join(w.text for w in words)

    def span_box(self, start: int, end: int) -> tuple[int, int, int, int]:
        """Pixel box for text[start:end]; cuts words proportionally if the
        match covers only part of a word (e.g. 'DOB:04/08/1998')."""
        xs0, ys0, xs1, ys1 = [], [], [], []
        for w, (s, e) in zip(self.words, self.offsets):
            if e <= start or s >= end:
                continue
            x0, y0, x1, y1 = w.box
            n = max(e - s, 1)
            lo, hi = max(start, s) - s, min(end, e) - s
            xs0.append(x0 + (x1 - x0) * lo / n)
            xs1.append(x0 + (x1 - x0) * hi / n)
            ys0.append(y0)
            ys1.append(y1)
        if not xs0:
            raise ValueError("span outside line")
        return int(min(xs0)), int(min(ys0)), int(max(xs1)) + 1, int(max(ys1)) + 1


def _split_line(text: str, box: tuple[float, float, float, float], conf: float) -> list[Word]:
    """Split one OCR line into words, giving each a proportional share of the box."""
    x0, y0, x1, y1 = box
    n = max(len(text), 1)
    words, pos = [], 0
    for token in text.split(" "):
        if token:
            words.append(Word(token, (x0 + (x1 - x0) * pos / n, y0,
                                      x0 + (x1 - x0) * (pos + len(token)) / n, y1), conf))
        pos += len(token) + 1
    return words


# ------------------------------------------------------------------ engines
def _ocr_rapidocr(img: np.ndarray) -> list[Line]:
    from rapidocr_onnxruntime import RapidOCR  # pip install rapidocr-onnxruntime

    global _RAPID
    try:
        _RAPID
    except NameError:
        _RAPID = RapidOCR()
    result, _ = _RAPID(img)
    lines = []
    for pts, text, conf in result or []:
        pts = np.array(pts, dtype=float)
        box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        words = _split_line(text.strip(), box, float(conf))
        if words:
            lines.append(Line(words))
    return lines


def _ocr_tesseract(img: np.ndarray) -> list[Line]:
    import pytesseract  # needs the Tesseract program installed too
    from pytesseract import Output

    d = pytesseract.image_to_data(img, output_type=Output.DICT, config="--psm 11")
    groups: dict[tuple, list[Word]] = {}
    for i, text in enumerate(d["text"]):
        text = text.strip()
        if not text or float(d["conf"][i]) < 0:
            continue
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        groups.setdefault(key, []).append(Word(text, (x, y, x + w, y + h), float(d["conf"][i]) / 100))
    return [Line(sorted(ws, key=lambda w: w.box[0])) for ws in groups.values()]


ENGINES = {"rapidocr": _ocr_rapidocr, "tesseract": _ocr_tesseract}


def run_ocr(img: np.ndarray, engine: str = "rapidocr", scale: float = 1.0) -> list[Line]:
    """OCR `img` (possibly upscaled by `scale`) and return lines in original pixels."""
    lines = ENGINES[engine](img)
    if scale != 1.0:
        for line in lines:
            for w in line.words:
                w.box = tuple(v / scale for v in w.box)
    return lines
