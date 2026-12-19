"""Label photos of a real chess set automatically when the position is known.

Drawing boxes by hand is slow. If we know which position is on the board, the
photo already contains everything needed:

1. the board finder gives the grid, and so the homography board -> photo;
2. the homography gives the camera pose, so a piece of known height standing
   on a known square can be projected into the photo as a box;
3. the current detector usually *finds* pieces even when it gets their type
   wrong, so its tighter box is used where it agrees with the projection,
   with the correct name from the known position.

Board coordinates are in squares: x to the right and y downwards as seen in
the rectified board, (0, 0) at its top-left corner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .fen import BoardMatrix
from .square_mapping import ORIENTATIONS, base_anchor, matrix_to_cell, pixel_to_cell, project_points

Box = Tuple[float, float, float, float]

# Typical Staunton proportions in squares: (height, base radius, top radius).
PIECE_SHAPE = {"P": (0.95, 0.27, 0.15), "R": (1.10, 0.31, 0.24), "N": (1.25, 0.31, 0.27),
               "B": (1.40, 0.30, 0.14), "Q": (1.65, 0.33, 0.20), "K": (1.85, 0.33, 0.16)}


@dataclass
class Label:
    symbol: str
    box: Box
    source: str          # "detector" (tight box from the model) or "projected"
    cell: Tuple[int, int]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class BoardCamera:
    """Camera pose recovered from the four board corners (TL, TR, BR, BL)."""

    def __init__(self, corners: np.ndarray, width: int, height: int):
        unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
        self.H = cv2.getPerspectiveTransform(unit, np.asarray(corners, np.float32)).astype(np.float64)
        centre = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]], np.float64)
        G = centre @ self.H
        h1, h2, h3 = G.T
        longest = float(max(width, height))
        # The board's axes are perpendicular and equally long, which fixes the
        # focal length f (with v = 1/f^2): a.v + b = 0 for both conditions.
        a = np.array([h1[0] * h2[0] + h1[1] * h2[1],
                      (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / 2])
        b = np.array([h1[2] * h2[2], (h1[2] ** 2 - h2[2] ** 2) / 2])
        v = -float(a @ b) / max(float(a @ a), 1e-12)
        f = v ** -0.5 if v > 0 else 0.0
        if not 0.5 * longest < f < 2.5 * longest:   # near top-down views do not determine f
            f = 0.75 * longest                        # a typical phone main camera
        self.focal = f
        g1, g2, g3 = h1 / [f, f, 1], h2 / [f, f, 1], h3 / [f, f, 1]
        s = 2.0 / (np.linalg.norm(g1) + np.linalg.norm(g2))
        if g3[2] < 0:
            s = -s
        r1, r2, t = g1 * s, g2 * s, g3 * s
        U, _, Vt = np.linalg.svd(np.stack([r1, r2, np.cross(r1, r2)], 1))
        R = U @ Vt
        self.P = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]]) @ np.hstack([R, t[:, None]])
        self.up = float(np.sign((-R.T @ t)[2]) or 1.0)   # the camera is above the board
        self.size = (width, height)

    def project(self, pts: np.ndarray) -> np.ndarray:
        q = (self.P @ np.hstack([pts, np.ones((len(pts), 1))]).T).T
        return q[:, :2] / q[:, 2:3]

    def piece_box(self, x: float, y: float, height: float, base: float, top: float) -> Box:
        """Box around an upright piece whose base is centred on board point (x, y)."""
        a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rim = lambda r, z: np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full(16, self.up * z)], 1)
        p = self.project(np.vstack([rim(base, 0.0), rim(base * 0.9, 0.12), rim(top, height)]))
        w, h = self.size
        x1, y1 = np.clip(p.min(0), 0, [w - 1, h - 1])
        x2, y2 = np.clip(p.max(0), 0, [w - 1, h - 1])
        return float(x1), float(y1), float(x2), float(y2)


def pieces_by_cell(board: BoardMatrix, orientation: int) -> Dict[Tuple[int, int], str]:
    """{(image row, image col): symbol} of a position seen in the given orientation."""
    return {matrix_to_cell(r, c, orientation): board[r][c]
            for r in range(8) for c in range(8) if board[r][c]}


def detections_by_cell(dets: Sequence, corners: np.ndarray) -> Dict[Tuple[int, int], object]:
    unit = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32)
    H = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), unit)
    out: Dict[Tuple[int, int], object] = {}
    for d, (x, y) in zip(dets, project_points([base_anchor(d.box) for d in dets], H)):
        cell = pixel_to_cell(x, y, 8.0)
        if cell is not None and cell not in out:
            out[cell] = d
    return out


def match_position(seen: Dict[Tuple[int, int], object], positions: Dict[str, BoardMatrix]
                   ) -> Tuple[Optional[str], int, float, float]:
    """Which known position, seen from which side, fits the detections best?

    Squares and colours count most, because the model is trusted least on piece
    types. Returns (name, orientation, score per piece, margin). The margin is
    the lead over the best *other* reading, in points: a piece on the right
    square is worth about 1, a contradiction about -1.
    """
    scored = []
    for name, board in positions.items():
        for o in ORIENTATIONS:
            want = pieces_by_cell(board, o)
            s = 0.0
            for cell, d in seen.items():
                t = want.get(cell)
                if t is None:
                    s -= 1.0
                else:
                    s += 0.5 + (0.5 if t.isupper() == d.symbol.isupper() else -1.0) + (0.25 if t == d.symbol else 0.0)
            s -= 0.5 * sum(cell not in seen for cell in want)
            scored.append((s, name, o, s / max(len(want), len(seen), 1)))
    scored.sort(reverse=True)
    if not scored:
        return None, 0, 0.0, 0.0
    best = scored[0]
    margin = best[0] - scored[1][0] if len(scored) > 1 else best[0]
    return best[1], best[2], best[3], margin


def fit_piece(camera: BoardCamera, cell: Tuple[int, int], symbol: str, box: Sequence[float],
              heights: Sequence[float]) -> Tuple[float, float]:
    """Best (height, IoU) of an upright piece standing anywhere near the middle of its square."""
    _, base, top = PIECE_SHAPE[symbol.upper()]
    best = (0.0, -1.0)
    for dx in (-0.25, -0.12, 0.0, 0.12, 0.25):
        for dy in (-0.25, -0.12, 0.0, 0.12, 0.25):
            for h in heights:
                s = iou(camera.piece_box(cell[1] + 0.5 + dx, cell[0] + 0.5 + dy, h, base, top), box)
                if s > best[1]:
                    best = (float(h), s)
    return best


def measure_heights(camera: BoardCamera, want: Dict[Tuple[int, int], str], seen: Dict) -> Dict[str, List[float]]:
    """Piece heights (in squares) that make the projection agree with the detected boxes."""
    out: Dict[str, List[float]] = {}
    for cell, symbol in want.items():
        d = seen.get(cell)
        if d is None or d.symbol.isupper() != symbol.isupper():
            continue
        usual = PIECE_SHAPE[symbol.upper()][0]
        h, score = fit_piece(camera, cell, symbol, d.box, usual * np.arange(0.6, 1.5, 0.08))
        if score > 0.75:
            out.setdefault(symbol.upper(), []).append(h)
    return out


def set_heights(samples: Dict[str, List[float]]) -> Dict[str, float]:
    """Heights for this chess set: measured per type, or standard ones scaled to the set."""
    ratios = [h / PIECE_SHAPE[t][0] for t, hs in samples.items() for h in hs]
    scale = float(np.clip(np.median(ratios), 0.7, 1.5)) if ratios else 1.0
    return {t: float(np.median(samples[t])) if len(samples.get(t, [])) >= 5 else PIECE_SHAPE[t][0] * scale
            for t in PIECE_SHAPE}


def label_photo(camera: BoardCamera, want: Dict[Tuple[int, int], str], dets: Sequence,
                heights: Dict[str, float], min_iou: float = 0.35) -> List[Label]:
    """One box per piece of the known position."""
    projected = {cell: camera.piece_box(cell[1] + 0.5, cell[0] + 0.5, heights[s.upper()], *PIECE_SHAPE[s.upper()][1:])
                 for cell, s in want.items()}
    pairs = sorted(((iou(box, d.box), cell, k) for cell, box in projected.items() for k, d in enumerate(dets)
                    if want[cell].isupper() == d.symbol.isupper()), key=lambda t: -t[0])
    chosen: Dict[Tuple[int, int], int] = {}
    for score, cell, k in pairs:
        if score < min_iou:
            break
        if cell not in chosen and k not in chosen.values():
            chosen[cell] = k
    return [Label(want[cell], tuple(dets[chosen[cell]].box) if cell in chosen else box,
                  "detector" if cell in chosen else "projected", cell)
            for cell, box in projected.items()]
