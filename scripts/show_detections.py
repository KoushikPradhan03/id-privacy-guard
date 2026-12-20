"""Draw the detected fields on an image so you can SEE what the pipeline found.

    python scripts/show_detections.py data/synthetic/images/0024_pan_clean.jpg --engine rapidocr
Writes <name>_detected.jpg next to your current folder.
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from idguard.pipeline import detect_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--engine", default="rapidocr", choices=["rapidocr", "tesseract"])
args = ap.parse_args()

img = cv2.imread(args.image)
matches = detect_file(args.image, engine=args.engine)
for m in matches:
    x0, y0, x1, y1 = m.box
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)
    cv2.putText(img, f"{m.field} {m.score:.1f}", (x0, max(y0 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    print(f"{m.field:8s} score={m.score:.1f} text={m.text!r}")
out = Path(args.image).stem + "_detected.jpg"
cv2.imwrite(out, img)
print("saved", out)
