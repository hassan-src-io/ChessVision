"""Convert ChessReD (real smartphone photos of 3-D chess sets) to YOLO format.

ChessReD: Masouris & van Gemert, "End-to-End Chess Recognition", 2023.
https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f  (CC BY-NC-SA 4.0)

Expected input (the dataset's own layout)::

    <root>/annotations.json
    <root>/images/...            (paths as listed in annotations.json)

Only the ChessReD2K subset has piece bounding boxes, so YOLO is trained on
its train/val images. Every image has piece *squares* (chessboard_position),
so ``meta_<split>.json`` stores the true placement of each image for
end-to-end evaluation (scripts/evaluate_photos.py), plus board corners where
annotated.

    python scripts/convert_chessred.py --root /content/chessred --out data/chessred

The ChessReD JSON layout was not documented where this was written, so the
script checks its assumptions (category names, box format) and stops with a
clear message if they do not hold.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.constants import CLASS_NAMES  # noqa: E402
from chessvision.fen import board_to_placement, empty_board  # noqa: E402

FILES, RANKS = "abcdefgh", "87654321"
PIECE_SYMBOL = {"pawn": "p", "knight": "n", "bishop": "b", "rook": "r", "queen": "q", "king": "k"}


def normalise_name(name: str) -> str:
    """'white-pawn', 'White Pawn', 'white_pawn' -> 'white_pawn'."""
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def category_map(categories) -> dict:
    """ChessReD category id -> our class index (or None for 'empty')."""
    out = {}
    for c in categories:
        n = normalise_name(c["name"])
        if n == "empty":
            out[c["id"]] = None
        elif n in CLASS_NAMES:
            out[c["id"]] = CLASS_NAMES.index(n)
        else:
            sys.exit(f"Unknown ChessReD category {c['name']!r}; update normalise_name().")
    return out


def to_symbol(class_idx: int) -> str:
    colour, piece = CLASS_NAMES[class_idx].split("_")
    s = PIECE_SYMBOL[piece]
    return s.upper() if colour == "white" else s


def split_ids(splits: dict, name: str):
    """(all image ids of a split, ChessReD2K image ids of that split).

    ChessReD2K may be nested (splits['chessred2k']['train']); if the file has
    no separate 2K split, the full split is returned for both.
    """
    alias = {"val": ("val", "validation", "valid")}.get(name, (name,))
    full = next((set(splits[a]["image_ids"]) for a in alias if a in splits and "image_ids" in splits[a]), None)
    sub = None
    for parent in ("chessred2k", "ChessReD2K", "chessred_2k"):
        if parent in splits:
            sub = next((set(splits[parent][a]["image_ids"]) for a in alias if a in splits[parent]), None)
    if full is None and sub is None:
        sys.exit(f"No split {name!r} in annotations: keys are {list(splits)}")
    return (full if full is not None else sub), (sub if sub is not None else full)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with annotations.json and images/")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "chessred"))
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    args = ap.parse_args()

    with open(os.path.join(args.root, "annotations.json"), encoding="utf8") as fh:
        A = json.load(fh)
    cats = category_map(A["categories"])
    images = {im["id"]: im for im in A["images"]}
    ann = A["annotations"]
    pieces = ann["pieces"] if isinstance(ann, dict) else ann
    corners_list = ann.get("corners", []) if isinstance(ann, dict) else []
    print("categories:", {c["id"]: c["name"] for c in A["categories"]})
    print("splits:", {k: (list(v) if isinstance(v, dict) and "image_ids" not in v else v.get("n_samples"))
                      for k, v in A["splits"].items()})
    print("example piece:", pieces[0])
    if corners_list:
        print("example corners:", corners_list[0])

    by_image = defaultdict(list)
    for p in pieces:
        by_image[p["image_id"]].append(p)
    corners = {c["image_id"]: c.get("corners", c) for c in corners_list}

    import cv2
    stats = Counter()
    full_ids, sub_ids = {}, {}
    for split in ("train", "val", "test"):
        full_ids[split], sub_ids[split] = split_ids(A["splits"], split)
    trained_on = sub_ids["train"] | sub_ids["val"]
    for split in ("train", "val", "test"):
        ids = full_ids[split] | sub_ids[split]
        if split == "test":
            ids -= trained_on            # never evaluate on a photo YOLO was trained on
        img_dir = os.path.join(args.out, "images", split)
        lbl_dir = os.path.join(args.out, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        meta = []
        for iid in sorted(ids):
            im = images[iid]
            src = os.path.join(args.root, im.get("path") or im["file_name"])
            board = empty_board()
            boxes = []
            for p in by_image[iid]:
                k = cats[p["category_id"]]
                if k is None:
                    continue
                sq = p["chessboard_position"]
                board[RANKS.index(sq[1])][FILES.index(sq[0])] = to_symbol(k)
                if "bbox" in p and p["bbox"]:
                    boxes.append((k, [float(v) for v in p["bbox"]]))
            if boxes and iid in sub_ids[split]:  # ChessReD2K images have boxes -> YOLO data
                w, h = im.get("width"), im.get("height")
                if not (w and h):
                    probe = cv2.imread(src)
                    h, w = probe.shape[:2]
                lines = []
                for k, (x, y, bw, bh) in boxes:
                    # COCO [x, y, w, h]; if it looks like [x1, y1, x2, y2] convert.
                    if bw > x and bh > y and (x + bw > w * 1.02 or y + bh > h * 1.02):
                        bw, bh = bw - x, bh - y
                        stats["xyxy_boxes"] += 1
                    if not (0 <= x <= w and 0 <= y <= h and 0 < bw <= w and 0 < bh <= h):
                        stats["bad_boxes"] += 1
                        continue
                    lines.append(f"{k} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
                name = f"{split}_{iid:05d}" + os.path.splitext(src)[1].lower()
                dst = os.path.join(img_dir, name)
                if not os.path.exists(dst):
                    if args.copy:
                        shutil.copy(src, dst)
                    else:
                        os.symlink(os.path.abspath(src), dst)
                with open(os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt"), "w") as fh:
                    fh.write("\n".join(lines) + "\n")
                stats[f"{split}_yolo_images"] += 1
                stats[f"{split}_boxes"] += len(lines)
            meta.append({"image": os.path.relpath(src, args.root).replace(os.sep, "/"), "image_id": iid,
                         "placement": board_to_placement(board), "chessred2k": iid in sub_ids[split],
                         "corners": corners.get(iid)})
            stats[f"{split}_images"] += 1
        with open(os.path.join(args.out, f"meta_{split}.json"), "w", encoding="utf8") as fh:
            json.dump(meta, fh)

    with open(os.path.join(args.out, "source.json"), "w", encoding="utf8") as fh:
        json.dump({"chessred_root": os.path.abspath(args.root)}, fh)
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf8") as fh:
        fh.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
        for i, n in enumerate(CLASS_NAMES):
            fh.write(f"  {i}: {n}\n")
    print(dict(stats))
    if stats["bad_boxes"]:
        print("WARNING: some boxes were outside the image; check the box format.")


if __name__ == "__main__":
    main()
