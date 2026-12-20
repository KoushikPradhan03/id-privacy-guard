"""Measure detector quality against the synthetic ground truth.

    python eval/run_eval.py --engine rapidocr --limit 100

Recall    : share of ground-truth fields whose box is >= 60% covered by a
            predicted box of the same field type.
Precision : share of predictions that overlap (>= 50% of their own area) a
            ground-truth box of the same field type.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from idguard.detectors import Match  # noqa: E402
from idguard.pipeline import DEFAULT_ANGLES, detect_file  # noqa: E402
from idguard.preprocess import load_image  # noqa: E402
from idguard.redact import detect_qr_boxes  # noqa: E402

FIELDS = ["aadhaar", "pan", "phone", "dob", "qr"]


def inter_area(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def area(b):
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--engine", default="rapidocr", choices=["rapidocr", "tesseract"])
    ap.add_argument("--limit", type=int, default=0, help="0 = all images")
    ap.add_argument("--out", default="eval/results.md")
    ap.add_argument("--no-rotate", action="store_true", help="baseline: read the image as-is only")
    args = ap.parse_args()

    data = Path(args.data)
    records = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    if args.limit:
        records = records[: args.limit]

    # stats[(noise, field)] = [tp_gt, total_gt, tp_pred, total_pred]
    stats = defaultdict(lambda: [0, 0, 0, 0])
    t0 = time.time()
    for n, rec in enumerate(records, 1):
        preds = detect_file(str(data / rec["file"]), engine=args.engine,
                            angles=(0,) if args.no_rotate else DEFAULT_ANGLES)
        preds += [Match("qr", "", box) for box in detect_qr_boxes(load_image(str(data / rec["file"])))]
        gts = [l for l in rec["labels"] if l["field"] in FIELDS]
        for noise in (rec["noise"], "ALL"):
            for f in FIELDS:
                s = stats[(noise, f)]
                g_f = [g for g in gts if g["field"] == f]
                p_f = [p for p in preds if p.field == f]
                for g in g_f:
                    s[1] += 1
                    covered = sum(inter_area(g["box"], p.box) for p in p_f) / area(g["box"])
                    s[0] += covered >= 0.6
                for p in p_f:
                    s[3] += 1
                    s[2] += any(inter_area(p.box, g["box"]) / area(p.box) >= 0.5 for g in g_f)
        if n % 25 == 0:
            print(f"  {n}/{len(records)} images ({time.time() - t0:.0f}s)")

    mode = "baseline (no rotation retries)" if args.no_rotate else f"angles {DEFAULT_ANGLES}"
    lines = [f"Engine: {args.engine} | images: {len(records)} | {mode}\n",
             "| noise | field | recall | precision | n(gt) |", "|---|---|---|---|---|"]
    for noise in ["ALL", "clean", "medium", "hard"]:
        for f in FIELDS:
            tp_g, tot_g, tp_p, tot_p = stats[(noise, f)]
            if not tot_g and not tot_p:
                continue
            rec_s = f"{tp_g / tot_g:.1%}" if tot_g else "-"
            prec_s = f"{tp_p / tot_p:.1%}" if tot_p else "-"
            lines.append(f"| {noise} | {f} | {rec_s} | {prec_s} | {tot_g} |")
    report = "\n".join(lines)
    print("\n" + report)
    Path(args.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
