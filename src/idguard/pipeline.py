"""Image in -> list of sensitive-field matches out."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from idguard.detectors import ALL_DETECTORS, Match
from idguard.ocr import run_ocr
from idguard.preprocess import enhance, load_image
from idguard.redact import detect_face_boxes, detect_qr_boxes, redact_image
from idguard.stamp import stamp_image, stamp_text


def _overlap(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1
    return inter / smaller


def _dedupe(matches: list[Match]) -> list[Match]:
    """If two detectors claim the same pixels keep the more confident one."""
    keep: list[Match] = []
    for m in sorted(matches, key=lambda m: -m.score):
        if all(_overlap(m.box, k.box) < 0.5 for k in keep):
            keep.append(m)
    return keep


# Tilted photos confuse OCR. We also read the image rotated by these angles and
# merge the results; boxes are mapped back to the original (unrotated) image.
DEFAULT_ANGLES = (0, 8, -8, 15, -15)


def _detect_once(img: np.ndarray, engine: str) -> list[Match]:
    processed, scale = enhance(img)
    lines = run_ocr(processed, engine=engine, scale=scale)
    return [m for detect in ALL_DETECTORS for m in detect(lines)]


def _rotate(img: np.ndarray, angle: float):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return rotated, cv2.invertAffineTransform(m)


def _unrotate(match: Match, inv: np.ndarray) -> Match:
    x0, y0, x1, y1 = match.box
    pts = np.array([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], dtype=np.float32)
    t = cv2.transform(pts, inv)[0]
    match.box = (int(t[:, 0].min()), int(t[:, 1].min()),
                 int(t[:, 0].max()) + 1, int(t[:, 1].max()) + 1)
    return match


def detect_image(img: np.ndarray, engine: str = "rapidocr",
                 angles: tuple[float, ...] = DEFAULT_ANGLES) -> list[Match]:
    matches: list[Match] = []
    for angle in angles:
        if angle == 0:
            matches += _detect_once(img, engine)
        else:
            rotated, inv = _rotate(img, angle)
            matches += [_unrotate(m, inv) for m in _detect_once(rotated, engine)]
    return _dedupe(matches)


def detect_file(path: str, engine: str = "rapidocr",
                angles: tuple[float, ...] = DEFAULT_ANGLES) -> list[Match]:
    return detect_image(load_image(path), engine=engine, angles=angles)


# ---------------------------------------------------------------- redaction
@dataclass
class RedactionReport:
    matches: list[Match] = field(default_factory=list)
    qr_codes: int = 0
    faces: int = 0

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.matches:
            counts[m.field] = counts.get(m.field, 0) + 1
        if self.qr_codes:
            counts["qr"] = self.qr_codes
        if self.faces:
            counts["face"] = self.faces
        return counts


def redact_array(img: np.ndarray, purpose: str | None = None, engine: str = "rapidocr",
                 angles: tuple[float, ...] = DEFAULT_ANGLES, mask_qr: bool = True,
                 mask_faces: bool = False) -> tuple[np.ndarray, RedactionReport]:
    """Detect -> black out -> (optionally) stamp. Returns (new image, report)."""
    report = RedactionReport(matches=detect_image(img, engine=engine, angles=angles))
    boxes = [m.box for m in report.matches]
    if mask_qr:
        qr = detect_qr_boxes(img)
        report.qr_codes = len(qr)
        boxes += qr
    if mask_faces:
        faces = detect_face_boxes(img)
        report.faces = len(faces)
        boxes += faces
    out = redact_image(img, boxes)
    if purpose:
        out = stamp_image(out, stamp_text(purpose))
    return out, report


def redact_file(src: str, dst: str | None = None, **kwargs) -> tuple[str, RedactionReport]:
    """Redact an image or PDF file. Returns (output path, report).
    The output is written fresh, so EXIF / GPS / document metadata is not copied."""
    src_p = Path(src)
    dst_p = Path(dst) if dst else src_p.with_name(f"{src_p.stem}_redacted{src_p.suffix}")
    if src_p.suffix.lower() == ".pdf":
        from idguard.pdf import redact_pdf   # lazy: PyMuPDF only needed for PDFs
        report = redact_pdf(str(src_p), str(dst_p), **kwargs)
    else:
        out, report = redact_array(load_image(str(src_p)), **kwargs)
        params = [cv2.IMWRITE_JPEG_QUALITY, 92] if dst_p.suffix.lower() in (".jpg", ".jpeg") else []
        if not cv2.imwrite(str(dst_p), out, params):
            raise OSError(f"Could not write {dst_p}")
    return str(dst_p), report
