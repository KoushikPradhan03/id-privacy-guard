"""PDF redaction with PyMuPDF.

Two kinds of pages are handled differently:

* TEXT pages (a real text layer, no embedded pictures): detectors run on the
  text itself and `apply_redactions()` DELETES the matched text from the page
  content - it is not just painted over, so it cannot be copied out.
* PICTURE pages (scans, or any page with an embedded image): the page is
  rendered, redacted like a normal image, and re-inserted as a picture. The
  original page content is dropped completely (the text layer is gone too).
"""
from __future__ import annotations

import cv2
import numpy as np

try:
    import pymupdf as fitz
except ImportError:  # older PyMuPDF
    import fitz

from idguard.detectors import ALL_DETECTORS
from idguard.ocr import Line, Word
from idguard.pipeline import DEFAULT_ANGLES, RedactionReport, redact_array
from idguard.stamp import stamp_text

MIN_WORDS_FOR_TEXT_PAGE = 3


def _lines_from_words(words) -> list[Line]:
    """PyMuPDF words -> OCR-style Lines (grouped by block and line number)."""
    groups: dict[tuple[int, int], list[Word]] = {}
    for x0, y0, x1, y1, text, block, line, _ in words:
        groups.setdefault((block, line), []).append(Word(text, (x0, y0, x1, y1)))
    return [Line(sorted(ws, key=lambda w: w.box[0])) for ws in groups.values()]


def _stamp_text_page(page, text: str) -> None:
    rect = page.rect
    size = max(10.0, min(rect.width, rect.height) / 32)
    tw = fitz.get_text_length(text, fontname="helv", fontsize=size)
    step_x, step_y = tw + size * 2, size * 4
    y = 0.0
    row = 0
    while y < rect.height + tw:
        x = -tw + (step_x / 2 if row % 2 else 0)
        while x < rect.width:
            pt = fitz.Point(x, y)
            page.insert_text(pt, text, fontsize=size, fontname="helv", color=(0.62, 0.62, 0.62),
                             morph=(pt, fitz.Matrix(30)))
            x += step_x
        y += step_y
        row += 1


def _render_bgr(page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def redact_pdf(src_path: str, dst_path: str, purpose: str | None = None, engine: str = "rapidocr",
               angles: tuple[float, ...] = DEFAULT_ANGLES, mask_qr: bool = True,
               mask_faces: bool = False, dpi: int = 200) -> RedactionReport:
    src = fitz.open(src_path)
    out = fitz.open()
    report = RedactionReport()
    text = stamp_text(purpose) if purpose else None

    for index, page in enumerate(src):
        words = page.get_text("words")
        is_text_page = len(words) >= MIN_WORDS_FOR_TEXT_PAGE and not page.get_images(full=True)

        if is_text_page:
            lines = _lines_from_words(words)
            matches = [m for detect in ALL_DETECTORS for m in detect(lines)]
            for m in matches:
                page.add_redact_annot(fitz.Rect(*m.box) + (-1.5, -1.5, 1.5, 1.5), fill=(0, 0, 0))
            page.apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
            report.matches += matches
            out.insert_pdf(src, from_page=index, to_page=index)
            if text:
                _stamp_text_page(out[-1], text)
        else:
            redacted, page_report = redact_array(
                _render_bgr(page, dpi), purpose=purpose, engine=engine, angles=angles,
                mask_qr=mask_qr, mask_faces=mask_faces)
            report.matches += page_report.matches
            report.qr_codes += page_report.qr_codes
            report.faces += page_report.faces
            ok, buf = cv2.imencode(".jpg", redacted, [cv2.IMWRITE_JPEG_QUALITY, 90])
            new_page = out.new_page(width=page.rect.width, height=page.rect.height)
            new_page.insert_image(new_page.rect, stream=buf.tobytes())

    out.set_metadata({})
    try:
        out.scrub()
    except Exception:  # scrub() options differ between PyMuPDF versions
        pass
    out.save(dst_path, garbage=4, deflate=True)
    out.close()
    src.close()
    return report
