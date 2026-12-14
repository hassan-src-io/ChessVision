"""Hand-crafted features for classifying one board square."""

from __future__ import annotations

from typing import Iterator, Tuple

import cv2
import numpy as np

CELL = 48
EMPTY_CLASS = 12  # classes 0..11 are pieces (see constants.CLASS_SYMBOLS)


def hog(gray: np.ndarray, cell: int = 8, bins: int = 9, block: int = 2) -> np.ndarray:
    """Histogram of Oriented Gradients (Dalal & Triggs), implemented in NumPy.

    Unsigned gradient orientation (0-180 deg) split into ``bins`` bins with
    linear interpolation between neighbouring bins; ``cell`` x ``cell`` pixel
    cells; overlapping ``block`` x ``block`` cell blocks, L2-Hys normalised.
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    pos = ang / (180.0 / bins) - 0.5
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    lo %= bins
    hi = (lo + 1) % bins
    ny, nx = g.shape[0] // cell, g.shape[1] // cell
    cy = (np.arange(ny * cell) // cell)[:, None]
    cx = (np.arange(nx * cell) // cell)[None, :]
    cell_idx = (cy * nx + cx).ravel()
    m = mag[:ny * cell, :nx * cell].ravel()
    f = frac[:ny * cell, :nx * cell].ravel()
    hist = np.zeros(ny * nx * bins, np.float32)
    np.add.at(hist, cell_idx * bins + lo[:ny * cell, :nx * cell].ravel(), m * (1 - f))
    np.add.at(hist, cell_idx * bins + hi[:ny * cell, :nx * cell].ravel(), m * f)
    hist = hist.reshape(ny, nx, bins)
    blocks = []
    for by in range(ny - block + 1):
        for bx in range(nx - block + 1):
            v = hist[by:by + block, bx:bx + block].ravel()
            v = v / np.sqrt((v * v).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v * v).sum() + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks)


def iter_cells(warped: np.ndarray) -> Iterator[Tuple[int, int, np.ndarray, Tuple[float, float, float, float]]]:
    """Yield (img_row, img_col, crop, box) for the 64 cells of a warped board."""
    size = warped.shape[0]
    c = size / 8.0
    for r in range(8):
        for col in range(8):
            x1, y1, x2, y2 = col * c, r * c, (col + 1) * c, (r + 1) * c
            crop = warped[int(y1):int(y2), int(x1):int(x2)]
            yield r, col, crop, (x1, y1, x2, y2)


def cell_features(crop: np.ndarray) -> np.ndarray:
    """HOG shape descriptor + background-relative intensity features."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.resize(gray, (CELL, CELL), interpolation=cv2.INTER_AREA)
    hog_vec = hog(gray)

    g = gray.astype(np.float32)
    ring = np.concatenate([g[:4].ravel(), g[-4:].ravel(), g[:, :4].ravel(), g[:, -4:].ravel()])
    bg = float(np.median(ring))
    centre = g[10:38, 10:38]
    rel = (centre - bg) / 64.0
    hist, _ = np.histogram(rel, bins=10, range=(-3, 3))
    hist = hist.astype(np.float32) / rel.size
    stats = np.array([
        rel.mean(), rel.std(), (rel < -0.6).mean(), (rel > 0.6).mean(),
        np.abs(rel).mean(), bg / 255.0, centre.std() / 64.0,
    ], np.float32)
    thumb = cv2.resize((g - bg) / 64.0, (12, 12), interpolation=cv2.INTER_AREA).ravel()
    return np.concatenate([hog_vec, hist, stats, thumb]).astype(np.float32)


def board_features(warped: np.ndarray) -> Tuple[np.ndarray, list]:
    feats, boxes = [], []
    for r, c, crop, box in iter_cells(warped):
        feats.append(cell_features(crop))
        boxes.append((r, c, box))
    return np.stack(feats), boxes
