"""Turn phone photos of your own chess set into training data, with no hand labelling.

    python scripts/own_photos.py prepare    # writes data/own/positions.html and data/own/photos/
    (set up each diagram, take ~5 photos of it, copy all photos into data/own/photos/)
    python scripts/own_photos.py label      # boxes, splits, previews, data/own/own_yolo.zip
    python scripts/own_photos.py merge --own data/own/yolo --chessred data/chessred   # on Colab

``label`` recognises which diagram each photo shows and from which side it was
taken, then draws the boxes (see chessvision/autolabel.py). Look through
data/own/check/ before training. Three positions are held out: photos of them
are never trained on, so scripts/evaluate_photos.py gives an honest score.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import shutil
import sys
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.autolabel import (BoardCamera, detections_by_cell, label_photo, match_position,  # noqa: E402
                                   measure_heights, pieces_by_cell, set_heights)
from chessvision.board_detection import find_board_corners  # noqa: E402
from chessvision.constants import CLASS_NAMES, SYMBOL_TO_CLASS  # noqa: E402
from chessvision.fen import board_to_placement, empty_board, placement_to_board  # noqa: E402

OWN = os.path.join(ROOT, "data", "own")
VAL, TEST = ("07",), ("04", "08", "12")     # whole positions, so no near-copies leak into the test
REAL = {"01": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
        "02": "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R",
        "03": "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2N2N2/PP2BPPP/R1BQ1RK1",
        "04": "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1"}


def positions() -> dict:
    """12 positions: four from real games, eight scattered so every piece type is seen everywhere."""
    out = dict(REAL)
    for k in range(5, 13):
        rng = random.Random(k)
        side = "KQRRBBNNPPP" if k <= 8 else "KQRBNP"
        squares = rng.sample(range(64), 2 * len(side))
        board = empty_board()
        for s, sq in zip(side + side.lower(), squares):
            board[sq // 8][sq % 8] = s
        out[f"{k:02d}"] = board_to_placement(board)
    return out


def prepare() -> None:
    import chess
    import chess.svg
    os.makedirs(os.path.join(OWN, "photos"), exist_ok=True)
    cards = "".join(
        f"<section><h2>Position {int(k)}</h2>{chess.svg.board(chess.BaseBoard(p), size=420)}"
        "<p><label><input type='checkbox'> 5 photos taken</label></p></section>"
        for k, p in positions().items())
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ChessVision: positions to photograph</title>
<style>body{{font:17px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:24px}}
section{{break-inside:avoid}}svg{{width:100%;height:auto}}h2{{margin:0 0 6px;font-size:20px}}</style>
<h1>Positions to photograph</h1>
<ul><li>Copy each diagram onto the board. Use the letters and numbers printed on the board.</li>
<li>Take 5 photos: from White's side, from Black's side, from two corners, and one from higher up.</li>
<li>Keep the whole board in the picture and fill most of the frame with it. Change the lighting between positions.</li>
<li>Take extra pieces off the board and out of the picture.</li>
<li>Copy all photos into <code>data/own/photos</code>. Names like <code>Position 5.1.jpeg</code> help.</li></ul>
<main>{cards}</main></html>"""
    path = os.path.join(OWN, "positions.html")
    with open(path, "w", encoding="utf8") as fh:
        fh.write(html)
    print("diagrams:", path)
    print("put the photos in:", os.path.join(OWN, "photos"))


def look_closer(det, img, box):
    """Run the detector on an enlarged view around one expected piece."""
    from chessvision.detector import Detection
    side = int(max(160, 3.0 * max(box[2] - box[0], box[3] - box[1])))
    x0 = int(np.clip((box[0] + box[2] - side) / 2, 0, max(0, img.shape[1] - side)))
    y0 = int(np.clip((box[1] + box[3] - side) / 2, 0, max(0, img.shape[0] - side)))
    return [Detection(d.symbol, d.confidence, (d.box[0] + x0, d.box[1] + y0, d.box[2] + x0, d.box[3] + y0))
            for d in det.detect(img[y0:y0 + side, x0:x0 + side], conf=0.05)]


def named_position(name: str):
    """Position number in a file name such as 'Position 5.2.jpeg', or None. Only used to confirm a guess."""
    m = re.search(r"position[ _-]*0*(\d{1,2})(?!\d)", os.path.basename(name), re.I)
    return f"{int(m.group(1)):02d}" if m else None


def write_yaml(folder: str, train: str, val: str) -> None:
    with open(os.path.join(folder, "data.yaml"), "w", encoding="utf8") as fh:
        fh.write(f"path: {os.path.abspath(folder)}\ntrain: {train}\nval: {val}\nnames:\n")
        fh.writelines(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES))


def label(args) -> None:
    from chessvision.detector import load_detector
    det = load_detector("photo")
    if det is None or det.input != "photo":
        sys.exit("models/chessvision_yolo_photo.onnx is missing.")
    files = sorted(f for f in glob.glob(os.path.join(args.photos, "**", "*"), recursive=True)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    if not files:
        sys.exit(f"No photos in {args.photos}")
    placements = positions()
    fixes = os.path.join(args.out, "corrections.json")     # {"03": "<FEN of what was really set up>"}
    if os.path.exists(fixes):
        with open(fixes, encoding="utf8") as fh:
            changed = json.load(fh)
        placements.update(changed)
        print("using corrected positions:", changed)
    boards = {k: placement_to_board(p) for k, p in placements.items()}
    good, skipped, samples = [], [], {}
    for f in files:
        name = os.path.relpath(f, args.photos)
        img = cv2.imread(f)
        if img is None:
            skipped.append((name, "cannot be opened"))
            continue
        scale = min(1.0, 1600 / max(img.shape[:2]))
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        corners = find_board_corners(img)
        if corners is None:
            skipped.append((name, "board not found"))
            continue
        dets = det.detect(img, conf=0.03)     # weak finds help place boxes, not recognise the position
        seen = detections_by_cell([d for d in dets if d.confidence >= 0.15], corners)
        key, orient, score, margin = match_position(seen, boards)
        if margin < 2 or (score < 0.35 and named_position(name) != key):
            skipped.append((name, f"not sure which position it shows (best guess {key}, "
                                  f"score {score:.2f}, lead {margin:.2f})"))
            continue
        cam = BoardCamera(corners, img.shape[1], img.shape[0])
        want = pieces_by_cell(boards[key], orient)
        for t, hs in measure_heights(cam, want, seen).items():
            samples.setdefault(t, []).extend(hs)
        good.append((name, img, key, orient, cam, want, dets))
    heights = set_heights(samples)

    out, check = os.path.join(args.out, "yolo"), os.path.join(args.out, "check")
    for d in (out, check):          # both are generated by this script
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(check)
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(out, "images", s))
        os.makedirs(os.path.join(out, "labels", s))
    meta, count, boxes = [], {}, {"detector": 0, "projected": 0}
    for i, (name, img, key, orient, cam, want, dets) in enumerate(good):
        split = "test" if key in TEST else "val" if key in VAL else "train"
        h, w = img.shape[:2]
        stem = f"own_{key}_{i:03d}"
        labels = label_photo(cam, want, dets, heights)
        closer = [d for lb in labels if lb.source == "projected" for d in look_closer(det, img, lb.box)]
        if closer:
            labels = label_photo(cam, want, list(dets) + closer, heights)
        cv2.imwrite(os.path.join(out, "images", split, stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(out, "labels", split, stem + ".txt"), "w") as fh:
            for lb in labels:
                x1, y1, x2, y2 = lb.box
                x1, x2, y1, y2 = max(x1, 0), min(x2, w), max(y1, 0), min(y2, h)
                fh.write(f"{SYMBOL_TO_CLASS[lb.symbol]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
        if split == "test":
            meta.append({"image": f"images/test/{stem}.jpg", "placement": board_to_placement(boards[key])})
        view = img.copy()
        for lb in labels:
            boxes[lb.source] += 1
            p1, p2 = (int(lb.box[0]), int(lb.box[1])), (int(lb.box[2]), int(lb.box[3]))
            cv2.rectangle(view, p1, p2, (0, 200, 0) if lb.source == "detector" else (0, 140, 255), 2)
            cv2.putText(view, lb.symbol, (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        cv2.imwrite(os.path.join(check, f"{stem}.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 85])
        count.setdefault(key, []).append(name)
        print(f"{name}: position {int(key)}, {split}")
    with open(os.path.join(out, "meta_test.json"), "w", encoding="utf8") as fh:
        json.dump(meta, fh)
    write_yaml(out, "images/train", "images/val")
    with zipfile.ZipFile(os.path.join(args.out, "own_yolo.zip"), "w") as z:
        for f in glob.glob(os.path.join(out, "**", "*"), recursive=True):
            if os.path.isfile(f):
                z.write(f, os.path.join("own", os.path.relpath(f, out)))
    print(f"\n{len(good)} of {len(files)} photos labelled; boxes: {boxes}")
    print("heights of your pieces, in squares:", {t: round(v, 2) for t, v in heights.items()})
    print("photos per position:", {int(k): len(count.get(k, [])) for k in boards})
    for name, why in skipped:
        print(f"SKIPPED {name}: {why}")
    print("Look through the boxes in", check)


def merge(args) -> None:
    """Training list: every ChessReD photo once, own photos repeated so they are not drowned out."""
    def images(folder, split):
        return sorted(os.path.abspath(f) for f in glob.glob(os.path.join(folder, "images", split, "*")))
    own, base = images(args.own, "train"), images(args.chessred, "train")
    if not own or not base:
        sys.exit(f"Nothing to merge: {len(own)} own and {len(base)} ChessReD training photos.")
    repeat = max(1, round(args.share * len(base) / ((1 - args.share) * len(own))))
    os.makedirs(args.out, exist_ok=True)
    # Distinct file names per repeat: YOLO finds a label by its image's path.
    for k in range(repeat):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(args.out, kind, f"own{k}"), exist_ok=True)
        for f in own:
            stem = os.path.splitext(os.path.basename(f))[0]
            shutil.copy(f, os.path.join(args.out, "images", f"own{k}", os.path.basename(f)))
            shutil.copy(os.path.join(args.own, "labels", "train", stem + ".txt"),
                        os.path.join(args.out, "labels", f"own{k}", stem + ".txt"))
    copies = sorted(glob.glob(os.path.join(os.path.abspath(args.out), "images", "own*", "*")))
    with open(os.path.join(args.out, "train.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(base + copies) + "\n")
    with open(os.path.join(args.out, "val.txt"), "w", encoding="utf8") as fh:
        fh.write("\n".join(images(args.chessred, "val") + images(args.own, "val")) + "\n")
    write_yaml(args.out, "train.txt", "val.txt")
    print(f"{len(base)} ChessReD + {len(own)} own photos x {repeat} ->", os.path.join(args.out, "data.yaml"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="write the diagrams to photograph")
    lb = sub.add_parser("label", help="label the photos")
    lb.add_argument("--photos", default=os.path.join(OWN, "photos"))
    lb.add_argument("--out", default=OWN)
    mg = sub.add_parser("merge", help="combine with ChessReD for training")
    mg.add_argument("--own", required=True)
    mg.add_argument("--chessred", required=True)
    mg.add_argument("--out", default=os.path.join(ROOT, "data", "mixed"))
    mg.add_argument("--share", type=float, default=0.3, help="share of own photos in each epoch")
    args = ap.parse_args()
    {"prepare": lambda a: prepare(), "label": label, "merge": merge}[args.cmd](args)


if __name__ == "__main__":
    main()
