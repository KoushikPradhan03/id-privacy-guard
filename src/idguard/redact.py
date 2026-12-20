"""Drawing the black boxes + finding non-text secrets (QR codes, faces)."""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def redact_image(img: np.ndarray, boxes: list[Box], pad: float = 0.15) -> np.ndarray:
    """Return a copy with every box filled solid black (pixels are destroyed,
    not hidden). `pad` grows each box by a fraction of its height so that OCR
    boxes that are slightly too tight still cover the whole glyphs."""
    out = img.copy()
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in boxes:
        p = int(6 + pad * (y1 - y0))
        cv2.rectangle(out, (max(x0 - p, 0), max(y0 - p, 0)),
                      (min(x1 + p, w - 1), min(y1 + p, h - 1)), (0, 0, 0), thickness=-1)
    return out


def detect_qr_boxes(img: np.ndarray) -> list[Box]:
    """Bounding boxes of QR codes (Aadhaar QR contains name, DOB, address, photo)."""
    det = cv2.QRCodeDetector()
    boxes: list[Box] = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for candidate in (img, gray, cv2.resize(gray, None, fx=1.5, fy=1.5)):
        scale = candidate.shape[1] / img.shape[1]
        try:
            ok, pts = det.detectMulti(candidate)
        except cv2.error:
            continue
        if ok and pts is not None:
            for quad in pts:
                quad = quad / scale
                boxes.append((int(quad[:, 0].min()), int(quad[:, 1].min()),
                              int(quad[:, 0].max()) + 1, int(quad[:, 1].max()) + 1))
            break
    return boxes


def detect_face_boxes(img: np.ndarray) -> list[Box]:
    """Optional: face photos via OpenCV's bundled Haar cascade (best effort).
    Returns [] if face detection is not available in this OpenCV build
    (OpenCV 5 moved CascadeClassifier out of the main package)."""
    if not hasattr(cv2, "CascadeClassifier"):
        return []
    path = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    boxes = []
    for x, y, w, h in faces:                      # grow box: hair, neck, shoulders
        mx, my = int(w * 0.35), int(h * 0.45)
        boxes.append((max(x - mx, 0), max(y - my, 0), x + w + mx, y + h + my))
    return boxes
