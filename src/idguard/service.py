"""Bytes in -> bytes out. Used by the web app (and a future REST API).

Everything is processed in memory. The only time a file touches disk is for
PDFs (PyMuPDF output goes through a temporary folder that is deleted at once).
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from idguard.pipeline import DEFAULT_ANGLES, RedactionReport, redact_array

MAX_PDF_PAGES = 5


@dataclass
class Result:
    data: bytes               # the redacted file
    mime: str
    filename: str
    report: RedactionReport
    preview_png: bytes        # something the browser can show


def _png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def redact_bytes(data: bytes, filename: str, *, purpose: str | None = None, engine: str = "rapidocr",
                 angles: tuple[float, ...] = DEFAULT_ANGLES, mask_qr: bool = True,
                 mask_faces: bool = False, max_pdf_pages: int = MAX_PDF_PAGES) -> Result:
    stem, ext = Path(filename).stem, Path(filename).suffix.lower()
    opts = dict(purpose=purpose, engine=engine, angles=angles, mask_qr=mask_qr, mask_faces=mask_faces)

    if ext == ".pdf":
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        from idguard.pdf import redact_pdf

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as e:
            raise ValueError("This does not look like a valid PDF file.") from e
        if len(doc) > max_pdf_pages:
            raise ValueError(f"PDF has {len(doc)} pages; this demo accepts at most {max_pdf_pages}.")
        doc.close()
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.pdf", Path(tmp) / "out.pdf"
            src.write_bytes(data)
            report = redact_pdf(str(src), str(dst), **opts)
            out_bytes = dst.read_bytes()
        result_doc = fitz.open(stream=out_bytes, filetype="pdf")
        preview = result_doc[0].get_pixmap(dpi=90).tobytes("png")
        result_doc.close()
        return Result(out_bytes, "application/pdf", f"{stem}_redacted.pdf", report, preview)

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read this file as an image or PDF.")
    out, report = redact_array(img, **opts)
    if ext == ".png":
        return Result(_png(out), "image/png", f"{stem}_redacted.png", report, _png(out))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Result(buf.tobytes(), "image/jpeg", f"{stem}_redacted.jpg", report, _png(out))
