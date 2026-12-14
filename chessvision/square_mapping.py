"""Map pixel positions in a rectified board image to chess squares.

The rectified image is a square of side ``size`` pixels split into an 8x8
grid. ``orientation`` says how the image is rotated relative to the
standard diagram (white at the bottom, a-file on the left), in degrees
counter-clockwise that the *board* is rotated in the picture:

* 0   - white at bottom (rank 1 at the bottom, a-file on the left)
* 90  - white on the right (rank 1 on the right, a-file at the bottom)
* 180 - black at bottom (rank 8 at the bottom, h-file on the left)
* 270 - white on the left (rank 1 on the left, a-file at the top)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .fen import BoardMatrix, empty_board, square_name

ORIENTATIONS = (0, 90, 180, 270)


def pixel_to_cell(x: float, y: float, size: float) -> Optional[Tuple[int, int]]:
    """Pixel -> (image_row, image_col) of the 8x8 grid, or None if outside."""
    if x < 0 or y < 0 or x >= size or y >= size:
        return None
    cell = size / 8.0
    return int(y // cell), int(x // cell)


def cell_to_matrix(img_row: int, img_col: int, orientation: int = 0) -> Tuple[int, int]:
    """Image grid cell -> board-matrix (row, col) where row 0 is rank 8."""
    r, c = img_row, img_col
    if orientation == 0:
        return r, c
    if orientation == 180:
        return 7 - r, 7 - c
    if orientation == 90:
        # Rank 1 on the right, a-file at the bottom.
        return c, 7 - r
    if orientation == 270:
        # Rank 1 on the left, a-file at the top.
        return 7 - c, r
    raise ValueError(f"orientation must be one of {ORIENTATIONS}")


def matrix_to_cell(row: int, col: int, orientation: int = 0) -> Tuple[int, int]:
    """Inverse of :func:`cell_to_matrix`."""
    if orientation == 0:
        return row, col
    if orientation == 180:
        return 7 - row, 7 - col
    if orientation == 90:
        return 7 - col, row
    if orientation == 270:
        return col, 7 - row
    raise ValueError(f"orientation must be one of {ORIENTATIONS}")


def pixel_to_square(x: float, y: float, size: float, orientation: int = 0) -> Optional[str]:
    cell = pixel_to_cell(x, y, size)
    if cell is None:
        return None
    return square_name(*cell_to_matrix(cell[0], cell[1], orientation))


def detection_anchor(box: Sequence[float]) -> Tuple[float, float]:
    """Point used to assign a bounding box to a square.

    For top-down views this is the box center. The proposal specifies centers;
    we keep it as a function so a 'lower-centre' anchor can be swapped in for
    angled shots where tall pieces lean into the square above.
    """
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


BASE_FRACTION = 0.2


def base_anchor(box: Sequence[float], base_fraction: float = BASE_FRACTION) -> Tuple[float, float]:
    """Where a 3-D piece stands, for a box drawn in an angled photo.

    A standing piece's box rises above its square, so its centre usually falls
    on the square *behind* it. The piece touches the board near the bottom of
    the box: we take the bottom-centre, raised by ``base_fraction`` of the box
    width (roughly the half-depth of the base seen at an angle).
    """
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, y2 - base_fraction * (x2 - x1)


def project_points(points: Sequence[Tuple[float, float]], H) -> List[Tuple[float, float]]:
    """Map photo pixels to rectified-board pixels with the warp homography ``H``."""
    import cv2
    import numpy as np
    if not len(points):
        return []
    pts = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return [tuple(map(float, p)) for p in cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)]


def build_board(detections: Sequence, size: float, orientation: int = 0,
                min_conf: float = 0.0, anchors: Optional[Sequence[Tuple[float, float]]] = None
                ) -> Tuple[BoardMatrix, Dict[str, object], List[tuple]]:
    """Place detections on the board.

    ``detections`` must already be sorted by confidence (highest first); a
    hash table (dict) keyed by square name keeps the first - i.e. most
    confident - detection for each square. Returns the board matrix, the
    square->detection table and the list of rejected (square, detection)
    conflicts.
    """
    board = empty_board()
    table: Dict[str, object] = {}
    conflicts: List[tuple] = []
    for i, det in enumerate(detections):
        if det.confidence < min_conf:
            continue
        x, y = anchors[i] if anchors is not None else detection_anchor(det.box)
        cell = pixel_to_cell(x, y, size)
        if cell is None:
            continue
        row, col = cell_to_matrix(cell[0], cell[1], orientation)
        sq = square_name(row, col)
        if sq in table:
            conflicts.append((sq, det))
            continue
        table[sq] = det
        board[row][col] = det.symbol
    return board, table, conflicts


def guess_orientation(detections: Sequence, size: float,
                      light_bottom_right: Optional[bool] = None,
                      anchors: Optional[Sequence[Tuple[float, float]]] = None) -> int:
    """Best-effort guess of board orientation.

    1. Square colours: in a standard diagram the bottom-right square (h1) is
       light. If the caller measured that the bottom-right square of the image
       is light, the orientation is 0 or 180; otherwise 90 or 270.
    2. Piece distribution: white pieces normally start on, and mostly stay
       near, their own side. Count white-minus-black pieces in each image
       half and pick the side with the most white material.
    """
    score = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    for i, det in enumerate(detections):
        x, y = anchors[i] if anchors is not None else detection_anchor(det.box)
        sign = 1.0 if det.symbol.isupper() else -1.0
        w = det.confidence
        score[0] += sign * w * (1 if y > size / 2 else -1)
        score[180] += sign * w * (1 if y < size / 2 else -1)
        score[90] += sign * w * (1 if x > size / 2 else -1)
        score[270] += sign * w * (1 if x < size / 2 else -1)
    candidates = list(ORIENTATIONS)
    if light_bottom_right is True:
        candidates = [0, 180]
    elif light_bottom_right is False:
        candidates = [90, 270]
    best = candidates[0]
    for o in candidates:
        if score[o] > score[best]:
            best = o
    return best
