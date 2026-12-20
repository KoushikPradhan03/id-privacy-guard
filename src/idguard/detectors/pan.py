from __future__ import annotations

import re

from idguard.detectors.base import Match
from idguard.ocr import Line

_STRICT = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
_CANDIDATE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{10}(?![A-Za-z0-9])")
_HOLDER_TYPES = set("ABCFGHLJPT")  # 4th letter = taxpayer type

_L2D = str.maketrans("OIZSBQ", "012580")   # letter -> digit lookalike
_D2L = str.maketrans("012580", "OIZSBQ")   # digit  -> letter lookalike


def _coerce(token: str) -> str:
    """Fix OCR confusions by position: 5 letters, 4 digits, 1 letter."""
    t = token.upper()
    return t[:5].translate(_D2L) + t[5:9].translate(_L2D) + t[9:].translate(_D2L)


def detect(lines: list[Line]) -> list[Match]:
    out = []
    for line in lines:
        for m in _CANDIDATE.finditer(line.text):
            fixed = _coerce(m.group(0))
            if _STRICT.match(fixed) and fixed[3] in _HOLDER_TYPES:
                exact = fixed == m.group(0)
                out.append(Match("pan", line.text[m.start():m.end()],
                                 line.span_box(m.start(), m.end()), 1.0 if exact else 0.8))
    return out
