from __future__ import annotations

from dataclasses import dataclass

# OCR often reads digits as look-alike letters. Same length mapping, so string
# offsets (and therefore pixel boxes) stay valid.
_TO_DIGIT = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1",
                           "|": "1", "i": "1", "Z": "2", "z": "2", "S": "5", "s": "5",
                           "B": "8", "g": "9"})


def digits_view(text: str) -> str:
    """Same-length copy of `text` with look-alike letters turned into digits."""
    return text.translate(_TO_DIGIT)


@dataclass
class Match:
    field: str                       # "aadhaar", "pan", "phone", "dob"
    text: str                        # what the OCR read
    box: tuple[int, int, int, int]   # x0, y0, x1, y1 in original-image pixels
    score: float = 1.0               # 1.0 = validated, lower = plausible only
