import pytest

fitz = pytest.importorskip("pymupdf")

from idguard.validators import verhoeff_check_digit  # noqa: E402


def _aadhaar():
    body = "29876543210"
    n = body + verhoeff_check_digit(body)
    return f"{n[:4]} {n[4:8]} {n[8:]}"


def test_text_pdf_number_is_really_removed(tmp_path):
    from idguard.pdf import redact_pdf

    number = _aadhaar()
    src, dst = tmp_path / "in.pdf", tmp_path / "out.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), f"Applicant Aadhaar number {number} submitted for verification", fontsize=12)
    page.insert_text((72, 130), "Hello this ordinary sentence must survive", fontsize=12)
    doc.save(str(src))
    doc.close()

    report = redact_pdf(str(src), str(dst), purpose="testing")
    assert report.summary() == {"aadhaar": 1}

    result = fitz.open(str(dst))
    text = result[0].get_text()
    assert number.replace(" ", "") not in text.replace(" ", "")   # not extractable any more
    assert "2987" not in text
    assert "ordinary sentence" in text                             # the rest is intact
    assert not result.metadata or not result.metadata.get("author")
