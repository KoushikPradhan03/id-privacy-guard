from idguard.detectors import aadhaar, dob, pan, phone
from idguard.detectors.base import Match

ALL_DETECTORS = [aadhaar.detect, pan.detect, phone.detect, dob.detect]

__all__ = ["Match", "ALL_DETECTORS"]
