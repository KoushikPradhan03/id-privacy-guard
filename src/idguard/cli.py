"""Command line:  python -m idguard redact card.jpg --purpose "SIM verification" """
from __future__ import annotations

import argparse
import sys

from idguard.pipeline import DEFAULT_ANGLES, redact_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="idguard", description="Mask sensitive fields in ID documents (offline).")
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("redact", help="redact an image or PDF")
    r.add_argument("input")
    r.add_argument("-o", "--output", help="default: <input>_redacted.<ext>")
    r.add_argument("--purpose", help='adds a watermark, e.g. "SIM verification"')
    r.add_argument("--engine", default="rapidocr", choices=["rapidocr", "tesseract"])
    r.add_argument("--fast", action="store_true", help="read the image only once (quicker, weaker on tilted photos)")
    r.add_argument("--no-qr", action="store_true", help="do not mask QR codes")
    r.add_argument("--faces", action="store_true", help="also mask faces (best effort)")
    args = ap.parse_args(argv)

    out_path, report = redact_file(
        args.input, args.output, purpose=args.purpose, engine=args.engine,
        angles=(0,) if args.fast else DEFAULT_ANGLES,
        mask_qr=not args.no_qr, mask_faces=args.faces)

    summary = report.summary()
    if summary:
        print("Masked: " + ", ".join(f"{n} x {field}" for field, n in summary.items()))
    else:
        print("Nothing sensitive was detected - please check the file yourself before sharing it.")
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
