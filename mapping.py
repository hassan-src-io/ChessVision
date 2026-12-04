"""
chessvision/position/mapping.py
===============================
Turns YOLO detections (pixel boxes) into an 8x8 board.

MATHS CONCEPT: PIXEL -> GRID MAPPING
------------------------------------
The rectified image is 640x640 px, so each square is 640 / 8 = 80 px.
For a point (x, y):
        img_col = x // 80        (integer division)
        img_row = y // 80
Example: (330, 250) -> col 4, row 3 -> square e5 (when rotation = 0).

ROTATION
--------
The camera may not have White at the bottom of the photo. `rotation` says
how far (clockwise, in degrees) the board appears turned in the image:
    0   : White at the bottom (normal)          a8 is top-left of the image
    90  : White on the left side                a1 is top-left of the image
    180 : White at the top (Black at bottom)    h1 is top-left of the image
    270 : White on the right side               h8 is top-left of the image
We convert the IMAGE cell (ir, ic) to the BOARD cell (r, c):
    0   : r = ir       c = ic
    90  : r = 7 - ic   c = ir
    180 : r = 7 - ir   c = 7 - ic
    270 : r = ic       c = 7 - ir

ANCHOR POINT (for tall pieces)
------------------------------
A tall piece (king, queen) photographed at an angle leans "up" in the image,
so its box centre can fall into the square ABOVE. The base of the piece is
a better guide. `anchor_ratio` picks a point inside the box:
    y_anchor = top + anchor_ratio * h       (0.5 = centre, 0.75 = lower)
Day 2 uses 0.5. On Day 6 we measure which value works best on real photos.

DSA CONCEPT: HASH TABLE (dict) FOR CONFLICTS
--------------------------------------------
best: dict[square -> Detection]. For each detection we look up its square
in O(1) average time. If the square is already taken, we keep the detection
with the HIGHER confidence and record the loser as a "conflict".
Total cost: O(n) for n detections.
"""
from __future__ import annotations

from dataclasses import dataclass

from chessvision.contracts import BOARD_PX, SQUARE_PX, Board, Detection
from chessvision.position.board import empty_board, rc_to_square, square_to_rc

VALID_ROTATIONS = (0, 90, 180, 270)

#: Where inside the bounding box we "read" the square. 0.5 = box centre.
#: Change this on Day 6 after running evaluate.py --sweep.
DEFAULT_ANCHOR_RATIO = 0.5


@dataclass(frozen=True)
class Conflict:
    """Two detections landed on the same square; `kept` won, `dropped` lost."""
    square: str
    kept: Detection
    dropped: Detection

    def describe(self) -> str:
        return (f"{self.square}: kept {self.kept.cls} ({self.kept.confidence:.2f}), "
                f"dropped {self.dropped.cls} ({self.dropped.confidence:.2f})")


def _check_rotation(rotation: int) -> None:
    if rotation not in VALID_ROTATIONS:
        raise ValueError(f"rotation must be one of {VALID_ROTATIONS}, got {rotation}")


def image_rc_to_board_rc(ir: int, ic: int, rotation: int = 0) -> tuple[int, int]:
    """Convert an IMAGE grid cell to a BOARD grid cell (see table in module docstring)."""
    _check_rotation(rotation)
    if rotation == 0:
        return ir, ic
    if rotation == 90:
        return 7 - ic, ir
    if rotation == 180:
        return 7 - ir, 7 - ic
    return ic, 7 - ir  # 270


def board_rc_to_image_rc(r: int, c: int, rotation: int = 0) -> tuple[int, int]:
    """Inverse of image_rc_to_board_rc (used by tests and for drawing overlays)."""
    _check_rotation(rotation)
    if rotation == 0:
        return r, c
    if rotation == 90:
        return c, 7 - r
    if rotation == 180:
        return 7 - r, 7 - c
    return 7 - c, r  # 270


def pixel_to_rc(x: float, y: float, rotation: int = 0) -> tuple[int, int] | None:
    """Pixel (x, y) in the rectified image -> board (row, col), or None if off the board."""
    if not (0 <= x < BOARD_PX and 0 <= y < BOARD_PX):
        return None
    ic = int(x) // SQUARE_PX     # integer division: which column of 80-px cells
    ir = int(y) // SQUARE_PX     # which row of 80-px cells
    return image_rc_to_board_rc(ir, ic, rotation)


def pixel_to_square(x: float, y: float, rotation: int = 0) -> str | None:
    """Pixel (x, y) -> square name like 'e4', or None if the point is off the board."""
    rc = pixel_to_rc(x, y, rotation)
    return None if rc is None else rc_to_square(*rc)


def square_center_px(square: str, rotation: int = 0) -> tuple[float, float]:
    """Centre pixel of a square in the rectified image (inverse of pixel_to_square)."""
    r, c = square_to_rc(square)
    ir, ic = board_rc_to_image_rc(r, c, rotation)
    return ic * SQUARE_PX + SQUARE_PX / 2, ir * SQUARE_PX + SQUARE_PX / 2


def anchor_point(det: Detection, anchor_ratio: float = DEFAULT_ANCHOR_RATIO) -> tuple[float, float]:
    """The point inside the box used to choose the square.

    x stays at the centre; y moves from the top of the box (0.0) to the
    bottom (1.0). 0.5 gives back the box centre exactly.
    """
    top = det.cy - det.h / 2
    return det.cx, top + anchor_ratio * det.h


def assign_squares(
    detections: list[Detection],
    rotation: int = 0,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
) -> tuple[dict[str, Detection], list[Conflict]]:
    """Core algorithm: one winning Detection per square, using a hash table.

    Returns (best, conflicts) where best maps 'e4' -> Detection.
    """
    _check_rotation(rotation)
    best: dict[str, Detection] = {}          # HASH TABLE: square -> best detection
    conflicts: list[Conflict] = []

    for det in detections:                    # O(n)
        x, y = anchor_point(det, anchor_ratio)
        sq = pixel_to_square(x, y, rotation)
        if sq is None:
            continue                          # box anchor is outside the board: ignore

        current = best.get(sq)                # O(1) average lookup
        if current is None:
            best[sq] = det
        elif det.confidence > current.confidence:
            best[sq] = det                    # new detection wins
            conflicts.append(Conflict(sq, kept=det, dropped=current))
        else:
            conflicts.append(Conflict(sq, kept=current, dropped=det))

    return best, conflicts


def map_to_board(
    detections: list[Detection],
    rotation: int = 0,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
) -> tuple[Board, list[Conflict]]:
    """CONTRACT FUNCTION: list[Detection] -> (Board, conflicts).

    Fills the 8x8 matrix from the winning detection on each square.
    """
    best, conflicts = assign_squares(detections, rotation, anchor_ratio)
    board = empty_board()
    for sq, det in best.items():
        r, c = square_to_rc(sq)
        board[r][c] = det.cls
    return board, conflicts


def confidence_grid(
    detections: list[Detection],
    rotation: int = 0,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
) -> list[list[float | None]]:
    """8x8 grid of the winning confidence on each square (None = empty).

    Used by the UI to colour uncertain squares.
    """
    best, _ = assign_squares(detections, rotation, anchor_ratio)
    grid: list[list[float | None]] = [[None] * 8 for _ in range(8)]
    for sq, det in best.items():
        r, c = square_to_rc(sq)
        grid[r][c] = det.confidence
    return grid
