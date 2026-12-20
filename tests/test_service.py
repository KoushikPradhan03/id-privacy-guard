import os

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from idguard.service import redact_bytes
from idguard.validators import verhoeff_check_digit

ENGINE = os.environ.get("IDGUARD_ENGINE", "rapidocr")


def _card_bytes(ext=".jpg"):
    body = "29876543210"
    n = body + verhoeff_check_digit(body)
    img = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(img).text((60, 120), f"{n[:4]} {n[4:8]} {n[8:]}", fill="black", font=ImageFont.load_default(54))
    ok, buf = cv2.imencode(ext, cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    return buf.tobytes()


def test_invalid_bytes_raise_value_error():
    with pytest.raises(ValueError):
        redact_bytes(b"this is not an image", "x.jpg", engine=ENGINE, angles=(0,))


@pytest.mark.parametrize("ext, mime", [(".jpg", "image/jpeg"), (".png", "image/png")])
def test_image_roundtrip(ext, mime):
    pytest.importorskip("rapidocr_onnxruntime" if ENGINE == "rapidocr" else "pytesseract")
    res = redact_bytes(_card_bytes(ext), f"card{ext}", purpose="testing", engine=ENGINE, angles=(0,))
    assert res.mime == mime and res.filename == f"card_redacted{ext}"
    assert res.report.summary() == {"aadhaar": 1}
    assert res.preview_png.startswith(b"\x89PNG")
    assert cv2.imdecode(np.frombuffer(res.data, np.uint8), cv2.IMREAD_COLOR) is not None


def test_pdf_page_limit():
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    for _ in range(3):
        doc.new_page()
    with pytest.raises(ValueError, match="at most 2"):
        redact_bytes(doc.tobytes(), "many.pdf", max_pdf_pages=2)
