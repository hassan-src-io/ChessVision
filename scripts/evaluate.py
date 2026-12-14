"""Evaluate recognition on held-out synthetic data.

Metrics
-------
* precision / recall of pieces (a piece counts as correct when the predicted
  symbol on its square matches the ground truth),
* per-square accuracy (all 64 squares, empty included),
* exact-board accuracy (all 64 squares right),
* mean inference time,
* for scenes: board-localisation success (mean corner error < 2% of the
  board side) and the same metrics end to end.

    python scripts/evaluate.py --data data/synth --out docs/results.json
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

from chessvision.constants import CLASS_SYMBOLS  # noqa: E402
from chessvision.detector import load_detector  # noqa: E402
from chessvision.fen import placement_to_board  # noqa: E402
from chessvision.pipeline import analyze  # noqa: E402


def compare_boards(pred, truth, stats, per_class):
    correct = 0
    for r in range(8):
        for c in range(8):
            p, t = pred[r][c], truth[r][c]
            if p == t:
                correct += 1
            if t is not None:
                per_class[t]["support"] += 1
            if p is not None:
                stats["pred_pieces"] += 1
                per_class[p]["pred"] += 1
                if p == t:
                    stats["tp"] += 1
                    per_class[p]["tp"] += 1
            if t is not None:
                stats["true_pieces"] += 1
    stats["squares"] += 64
    stats["correct_squares"] += correct
    stats["boards"] += 1
    stats["exact"] += int(correct == 64)


def summarise(stats, per_class, times):
    prec = stats["tp"] / max(1, stats["pred_pieces"])
    rec = stats["tp"] / max(1, stats["true_pieces"])
    return {
        "boards": stats["boards"],
        "piece_precision": round(prec, 4),
        "piece_recall": round(rec, 4),
        "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
        "per_square_accuracy": round(stats["correct_squares"] / max(1, stats["squares"]), 4),
        "exact_board_accuracy": round(stats["exact"] / max(1, stats["boards"]), 4),
        "mean_inference_ms": round(float(np.mean(times)), 1) if times else None,
        "per_class": {s: {"precision": round(v["tp"] / max(1, v["pred"]), 4),
                          "recall": round(v["tp"] / max(1, v["support"]), 4),
                          "support": v["support"]} for s, v in per_class.items()},
    }


def new_stats():
    return ({k: 0 for k in ("tp", "pred_pieces", "true_pieces", "squares", "correct_squares",
                            "boards", "exact")},
            {s: {"tp": 0, "pred": 0, "support": 0} for s in CLASS_SYMBOLS})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "synth"))
    ap.add_argument("--detector", default=None, help="onnx | pt | mlp")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--limit", type=int, default=10_000)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "results.json"))
    args = ap.parse_args()

    det = load_detector(args.detector)
    if det is None:
        sys.exit("No trained model in ./models - train one first.")
    print("detector:", det.name)
    results = {"detector": det.name, "conf": args.conf}

    # 1) Rectified test boards (known orientation) -> recognition quality.
    with open(os.path.join(args.data, "test_meta.json")) as fh:
        meta = json.load(fh)[:args.limit]
    stats, per_class = new_stats()
    times = []
    for m in meta:
        img = cv2.imread(os.path.join(args.data, m["image"]))
        res = analyze(img, det, rectified=True, orientation=m["orientation"], conf=args.conf)
        times.append(det.last_inference_ms)
        compare_boards(res.board, placement_to_board(m["fen"]), stats, per_class)
    results["rectified_test"] = summarise(stats, per_class, times)
    print("rectified:", {k: v for k, v in results["rectified_test"].items() if k != "per_class"})

    # Orientation guessing on the same boards.
    hits = 0
    for m in meta:
        img = cv2.imread(os.path.join(args.data, m["image"]))
        res = analyze(img, det, rectified=True, orientation="auto", conf=args.conf)
        hits += int(res.orientation == m["orientation"])
    results["orientation_auto_accuracy"] = round(hits / max(1, len(meta)), 4)
    print("auto-orientation accuracy:", results["orientation_auto_accuracy"])

    # 2) Camera-like scenes -> board localisation + end-to-end recognition.
    path = os.path.join(args.data, "scenes_meta.json")
    if os.path.exists(path):
        with open(path) as fh:
            scenes = json.load(fh)[:args.limit]
        stats, per_class = new_stats()
        times, found, located, errs, loc_times = [], 0, 0, [], []
        for m in scenes:
            img = cv2.imread(os.path.join(args.data, m["image"]))
            t0 = time.perf_counter()
            res = analyze(img, det, orientation=0, conf=args.conf)
            loc_times.append(res.timings_ms.get("board_detection", 0))
            truth = placement_to_board(m["fen"])
            if not res.ok:
                compare_boards([[None] * 8 for _ in range(8)], truth, stats, per_class)
                continue
            found += 1
            gt = np.array(m["corners"], np.float32)
            side = np.linalg.norm(gt[0] - gt[1])
            err = float(np.mean(np.linalg.norm(res.corners - gt, axis=1)) / side)
            errs.append(err)
            located += int(err < 0.02)
            times.append(det.last_inference_ms)
            compare_boards(res.board, truth, stats, per_class)
        e2e = summarise(stats, per_class, times)
        e2e.update({
            "board_found_rate": round(found / max(1, len(scenes)), 4),
            "board_located_rate_err_lt_2pct": round(located / max(1, len(scenes)), 4),
            "median_corner_error_pct": round(100 * float(np.median(errs)), 2) if errs else None,
            "mean_board_detection_ms": round(float(np.mean(loc_times)), 1),
        })
        results["scenes_end_to_end"] = e2e
        print("scenes:", {k: v for k, v in e2e.items() if k != "per_class"})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
