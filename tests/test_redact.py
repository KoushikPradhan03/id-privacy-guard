import os

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from idguard.pipeline import detect_image, redact_array
from idguard.redact import detect_face_boxes, detect_qr_boxes, redact_image
from idguard.stamp import stamp_image, stamp_text
from idguard.validators import verhoeff_check_digit

ENGINE = os.environ.get("IDGUARD_ENGINE", "rapidocr")


def white(w=600, h=300):
    return np.full((h, w, 3), 255, dtype=np.uint8)


def test_redact_image_destroys_pixels_inside_box_only():
    img = np.random.default_rng(0).integers(1, 255, (200, 300, 3), dtype=np.uint8)
    out = redact_image(img, [(50, 50, 150, 100)])
    assert (out[60:90, 60:140] == 0).all()
    assert np.array_equal(out[0:20, 0:20], img[0:20, 0:20])      # far away: untouched
    assert not np.array_equal(out, img) and img.max() > 0          # original not modified


def test_stamp_keeps_size_and_changes_pixels():
    img = white()
    out = stamp_image(img, stamp_text("SIM verification"))
    assert out.shape == img.shape
    assert (out != 255).any()


def test_stamp_text_format():
    import datetime
    assert stamp_text("sim card", datetime.date(2026, 12, 17)) == "FOR SIM CARD ONLY - 17 Dec 2026"


def test_qr_code_is_found():
    enc = getattr(cv2, "QRCodeEncoder", None)
    if enc is None:
        pytest.skip("this OpenCV build has no QR encoder")
    qr = enc.create().encode("synthetic-test-payload")
    qr = cv2.resize(cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR) if qr.ndim == 2 else qr, None, fx=6, fy=6,
                    interpolation=cv2.INTER_NEAREST)
    canvas = white(700, 500)
    canvas[100:100 + qr.shape[0], 150:150 + qr.shape[1]] = qr
    boxes = detect_qr_boxes(canvas)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    ix = max(0, min(x1, 150 + qr.shape[1]) - max(x0, 150))
    iy = max(0, min(y1, 100 + qr.shape[0]) - max(y0, 100))
    assert ix * iy / (qr.shape[0] * qr.shape[1]) > 0.7      # box covers most of the QR


def _card_with_aadhaar():
    body = "29876543210"
    num = body + verhoeff_check_digit(body)
    text = f"{num[:4]} {num[4:8]} {num[8:]}"
    img = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(img).text((60, 120), text, fill="black", font=ImageFont.load_default(54))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def test_end_to_end_aadhaar_is_gone_after_redaction():
    pytest.importorskip("rapidocr_onnxruntime" if ENGINE == "rapidocr" else "pytesseract")
    img = _card_with_aadhaar()
    before = detect_image(img, engine=ENGINE, angles=(0,))
    assert [m.field for m in before] == ["aadhaar"]

    out, report = redact_array(img, purpose="testing", engine=ENGINE, angles=(0,))
    assert report.summary() == {"aadhaar": 1}
    x0, y0, x1, y1 = before[0].box
    assert (out[y0 + 5:y1 - 5, x0 + 5:x1 - 5].mean()) < 60          # box is (nearly) black
    assert detect_image(out, engine=ENGINE, angles=(0,)) == []      # number cannot be read back


def test_face_detection_degrades_gracefully_without_cascade(monkeypatch):
    monkeypatch.delattr(cv2, "CascadeClassifier", raising=False)    # simulate OpenCV 5
    assert detect_face_boxes(white()) == []
