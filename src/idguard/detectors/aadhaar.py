from __future__ import annotations

import re

from idguard.detectors.base import Match, digits_view
from idguard.ocr import Line
from idguard.validators import is_valid_aadhaar

# 4-4-4 digit groups (or 12 solid digits), not part of a longer digit run.
_PATTERN = re.compile(r"(?<!\d)([2-9]\d{3})[ -]?(\d{4})[ -]?(\d{4})(?!\d)")


def detect(lines: list[Line], strict: bool = False) -> list[Match]:
    """Find Aadhaar numbers.

    Valid Verhoeff checksum -> score 1.0. A number that has the right shape but
    fails the checksum is probably an OCR misread of a real one; for a privacy
    tool it is safer to mask it, so it is kept with score 0.5 unless strict=True.
    """
    out = []
    for line in lines:
        view = digits_view(line.text)
        for m in _PATTERN.finditer(view):
            valid = is_valid_aadhaar(m.group(0))
            if not valid and strict:
                continue
            out.append(Match("aadhaar", line.text[m.start():m.end()],
                             line.span_box(m.start(), m.end()), 1.0 if valid else 0.5))
    return out
