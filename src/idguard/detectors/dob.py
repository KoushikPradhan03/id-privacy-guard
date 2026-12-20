from __future__ import annotations

import re

from idguard.detectors.base import Match, digits_view
from idguard.ocr import Line

_PATTERN = re.compile(r"(?<!\d)(0[1-9]|[12]\d|3[01])[/\-.](0[1-9]|1[0-2])[/\-.]((?:19|20)\d{2})(?!\d)")


def detect(lines: list[Line]) -> list[Match]:
    out = []
    for line in lines:
        view = digits_view(line.text)
        for m in _PATTERN.finditer(view):
            out.append(Match("dob", line.text[m.start():m.end()],
                             line.span_box(m.start(), m.end())))
    return out
