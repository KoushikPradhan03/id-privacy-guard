from __future__ import annotations

import re

from idguard.detectors.base import Match, digits_view
from idguard.ocr import Line

# Indian mobile: 10 digits starting 6-9, optional +91 / 0, optional 5-5 split.
_PATTERN = re.compile(r"(?<!\d)(?:\+?91[ -]?|0)?([6-9]\d{4}[ -]?\d{5})(?!\d)")


def detect(lines: list[Line]) -> list[Match]:
    out = []
    for line in lines:
        view = digits_view(line.text)
        for m in _PATTERN.finditer(view):
            out.append(Match("phone", line.text[m.start():m.end()],
                             line.span_box(m.start(), m.end())))
    return out
