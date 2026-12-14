"""Generate the synthetic YOLO dataset and the end-to-end scene test set.

Usage:
    python scripts/generate_dataset.py --out data/synth --train 3000 --val 400 --test 300 --scenes 200
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chessvision.constants import CLASS_NAMES  # noqa: E402
from chessvision.synth import (photometric, random_position, render_board, render_scene,  # noqa: E402
                               small_warp, to_yolo_lines)


def degrade_resolution(img: np.ndarray, rng: random.Random) -> np.ndarray:
    if rng.random() < 0.5:
        h, w = img.shape[:2]
        f = rng.uniform(0.35, 0.8)
        small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


def make_split(out: str, split: str, n: int, seed: int, size: int = 640) -> list:
    rng = random.Random(seed)
    img_dir = os.path.join(out, "images", split)
    lbl_dir = os.path.join(out, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    meta = []
    for i in range(n):
        orientation = rng.choice([0, 0, 0, 180, 90, 270])
        rb = render_board(random_position(rng), size, orientation, rng)
        rb = small_warp(rb, rng)
        img = photometric(degrade_resolution(rb.image, rng), rng, strength=0.8)
        name = f"{split}_{i:05d}"
        cv2.imwrite(os.path.join(img_dir, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        with open(os.path.join(lbl_dir, name + ".txt"), "w") as fh:
            fh.write("\n".join(to_yolo_lines(rb.labels, size)))
        meta.append({"image": f"images/{split}/{name}.jpg", "fen": rb.fen, "orientation": orientation})
    return meta


def make_scenes(out: str, n: int, seed: int) -> list:
    rng = random.Random(seed)
    sdir = os.path.join(out, "scenes")
    os.makedirs(sdir, exist_ok=True)
    meta = []
    for i in range(n):
        rb = render_board(random_position(rng), 640, 0, rng)
        sc = render_scene(rb, rng)
        name = f"scene_{i:04d}.jpg"
        cv2.imwrite(os.path.join(sdir, name), sc.image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        meta.append({"image": f"scenes/{name}", "fen": rb.fen, "orientation": 0,
                     "corners": sc.corners.round(2).tolist()})
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=400)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--scenes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    out = os.path.abspath(args.out)

    for split, n, off in (("train", args.train, 0), ("val", args.val, 1), ("test", args.test, 2)):
        meta = make_split(out, split, n, args.seed * 10 + off)
        with open(os.path.join(out, f"{split}_meta.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"{split}: {n} images")
    if args.scenes:
        meta = make_scenes(out, args.scenes, args.seed * 10 + 3)
        with open(os.path.join(out, "scenes_meta.json"), "w") as fh:
            json.dump(meta, fh)
        print(f"scenes: {args.scenes} images")

    with open(os.path.join(out, "data.yaml"), "w") as fh:
        fh.write(f"path: {out.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        fh.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    print("wrote", os.path.join(out, "data.yaml"))


if __name__ == "__main__":
    main()
