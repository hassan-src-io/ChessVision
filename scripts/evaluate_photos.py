"""End-to-end evaluation on real photos (ChessReD test split, see convert_chessred.py).

For each held-out photo the full pipeline runs: board localisation (or the
annotated corners, with --gt-corners), piece detection on the photo,
projection of each piece's base onto the board, and the FEN placement.

Two orientation settings are reported:

* ``auto``: the pipeline guesses which side White plays from;
* ``set``: the orientation is given, as a user can do in the sidebar
  (measured as the best of the four orientations).

    python scripts/evaluate_photos.py --data data/chessred --detector photo --out docs/results_photo.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.detector import load_detector  # noqa: E402
from chessvision.fen import placement_to_board  # noqa: E402
from chessvision.pipeline import analyze  # noqa: E402
from chessvision.square_mapping import ORIENTATIONS, build_board  # noqa: E402


def compare(pred, truth) -> dict:
    tp = fp = fn = correct = 0
    for r in range(8):
        for c in range(8):
            p, t = pred[r][c], truth[r][c]
            correct += p == t
            if p and p == t:
                tp += 1
            else:
                fp += bool(p)
                fn += bool(t)
    return {"tp": tp, "fp": fp, "fn": fn, "correct": correct}


def summarise(rows) -> dict:
    n = len(rows)
    if not n:
        return {"boards": 0}
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    errors = [64 - r["correct"] for r in rows]
    p = tp / max(tp + fp, 1)
    rc = tp / max(tp + fn, 1)
    return {"boards": n, "piece_precision": round(p, 4), "piece_recall": round(rc, 4),
            "f1": round(2 * p * rc / max(p + rc, 1e-9), 4),
            "per_square_accuracy": round(sum(r["correct"] for r in rows) / (64 * n), 4),
            "exact_board_accuracy": round(sum(e == 0 for e in errors) / n, 4),
            "at_most_1_error": round(sum(e <= 1 for e in errors) / n, 4),
            "mean_square_errors": round(float(np.mean(errors)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chessred"))
    ap.add_argument("--images", default=None, help="ChessReD root (default: from --data/source.json)")
    ap.add_argument("--detector", default="photo")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--gt-corners", action="store_true", help="use annotated corners (ChessReD2K only)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "results_photo.json"))
    args = ap.parse_args()

    det = load_detector(args.detector)
    if det is None or det.input != "photo":
        sys.exit("No photo detector in ./models (models/chessvision_yolo_photo.onnx).")
    with open(os.path.join(args.data, "meta_test.json"), encoding="utf8") as fh:
        meta = json.load(fh)
    images_root = args.images
    if images_root is None:
        with open(os.path.join(args.data, "source.json"), encoding="utf8") as fh:
            images_root = json.load(fh)["chessred_root"]
    if args.gt_corners:
        meta = [m for m in meta if m.get("corners")]
    # Only photos that were downloaded (the full test split is 2,129 photos).
    meta = [m for m in meta if os.path.exists(os.path.join(images_root, m["image"]))]
    rng = np.random.default_rng(0)
    if len(meta) > args.limit:      # spread the sample over all test games
        meta = [meta[i] for i in sorted(rng.choice(len(meta), args.limit, replace=False))]

    auto_rows, set_rows, times, found = [], [], [], 0
    for i, m in enumerate(meta):
        img = cv2.imread(os.path.join(images_root, m["image"]))
        truth = placement_to_board(m["placement"])
        corners = None
        if args.gt_corners:
            corners = np.array(list(m["corners"].values()), np.float32)
        t0 = time.perf_counter()
        res = analyze(img, det, corners=corners, conf=args.conf)
        times.append((time.perf_counter() - t0) * 1000)
        if not res.ok:
            miss = compare([[None] * 8 for _ in range(8)], truth)
            auto_rows.append(miss)
            set_rows.append(miss)
            continue
        found += 1
        auto_rows.append(compare(res.board, truth))
        best = max((compare(build_board(res.detections, 640, o, min_conf=args.conf)[0], truth)
                    for o in ORIENTATIONS), key=lambda r: r["correct"])
        set_rows.append(best)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(meta)}  set-orientation so far: {summarise(set_rows)}")

    results = {"detector": det.name, "conf": args.conf,
               "corners": "annotated" if args.gt_corners else "detected",
               "board_found_rate": round(found / max(len(meta), 1), 4),
               "mean_total_ms": round(float(np.mean(times)), 1) if times else None,
               "orientation_auto": summarise(auto_rows),
               "orientation_set": summarise(set_rows)}
    print(json.dumps(results, indent=2))
    with open(args.out, "w", encoding="utf8") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
