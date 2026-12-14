"""Train the torch-free square classifier (HOG features + NumPy MLP).

    python scripts/train_square_classifier.py --data data/synth
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.constants import SYMBOL_TO_CLASS  # noqa: E402
from chessvision.features import EMPTY_CLASS, board_features  # noqa: E402
from chessvision.fen import placement_to_board  # noqa: E402
from chessvision.mlp import MLP  # noqa: E402
from chessvision.square_mapping import cell_to_matrix  # noqa: E402


def cell_labels(fen: str, orientation: int) -> np.ndarray:
    board = placement_to_board(fen)
    out = np.empty(64, np.int64)
    for r in range(8):
        for c in range(8):
            row, col = cell_to_matrix(r, c, orientation)
            sym = board[row][col]
            out[r * 8 + c] = SYMBOL_TO_CLASS[sym] if sym else EMPTY_CLASS
    return out


def load_split(data: str, split: str, limit: int, keep_empty: float, seed: int):
    with open(os.path.join(data, f"{split}_meta.json")) as fh:
        meta = json.load(fh)[:limit]
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i, m in enumerate(meta):
        img = cv2.imread(os.path.join(data, m["image"]))
        feats, _ = board_features(img)
        labels = cell_labels(m["fen"], m["orientation"])
        mask = (labels != EMPTY_CLASS) | (rng.random(64) < keep_empty)
        X.append(feats[mask]); y.append(labels[mask])
        if (i + 1) % 500 == 0:
            print(f"  {split}: {i + 1}/{len(meta)} boards", flush=True)
    return np.concatenate(X), np.concatenate(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "synth"))
    ap.add_argument("--train-limit", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "square_mlp.npz"))
    args = ap.parse_args()

    print("extracting features ...", flush=True)
    Xtr, ytr = load_split(args.data, "train", args.train_limit, keep_empty=0.35, seed=0)
    Xva, yva = load_split(args.data, "val", 10_000, keep_empty=1.0, seed=1)
    print(f"train {Xtr.shape}, val {Xva.shape}", flush=True)

    counts = np.bincount(ytr, minlength=13).astype(np.float32)
    class_weight = (counts.sum() / (13 * np.maximum(counts, 1))) ** 0.5

    model = MLP(Xtr.shape[1], [int(h) for h in args.hidden.split(",")], 13, seed=0)
    hist = model.fit(Xtr, ytr, Xva, yva, epochs=args.epochs, class_weight=class_weight.astype(np.float32))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as fh:
        json.dump(hist, fh, indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
