"""
chessvision/contracts.py
========================
The SHARED DATA CONTRACT for all three modules (M1 Vision, M2 Position, M3 Search).

Why this file exists
--------------------
Each module is built by a different person. The only thing they share is the
*shape* of the data passed between them. If everybody imports these classes
from one place, nobody can "accidentally" change a field name and break a
teammate's code.

Rules (agreed on Day 1, frozen after Day 3)
-------------------------------------------
* Any change here needs approval from ALL THREE members.
* Detections are always sorted by confidence, highest first.
* Board coordinates: row 0 = rank 8 (top), col 0 = file a (left),
  i.e. the board as seen from White's side.

Pipeline
--------
    frame --[M1]--> RectifiedBoard + list[Detection]
          --[M2]--> Board + FEN
          --[M3]--> EngineResult + list[SearchResult]
"""
from __future__ import annotations  # lets us write "str | None" in type hints everywhere

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

#: The rectified (top-down) board image is BOARD_PX x BOARD_PX pixels.
BOARD_PX: int = 640

#: Size of one square in the rectified image: 640 // 8 = 80 pixels.
SQUARE_PX: int = BOARD_PX // 8

#: The 12 piece classes. "w"/"b" = colour, then P N B R Q K.
#: The ORDER matters: it is also the class-index order used to train YOLO.
PIECES: list[str] = [
    "wP", "wN", "wB", "wR", "wQ", "wK",
    "bP", "bN", "bB", "bR", "bQ", "bK",
]

#: Type alias for the board: an 8x8 list of lists (a 2D array).
#: Each cell holds a piece code from PIECES, or None for an empty square.
Board = list[list[Optional[str]]]


# --------------------------------------------------------------------------
# M1 -> M2
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection:
    """One piece found by the YOLO detector (M1 -> M2).

    frozen=True makes it immutable (and hashable), so nobody can
    change a detection after M1 has produced it.
    """
    cls: str            # one of PIECES, e.g. "wQ"
    confidence: float   # 0.0 .. 1.0
    cx: float           # bounding-box centre x, in rectified-image pixels
    cy: float           # bounding-box centre y, in rectified-image pixels
    w: float            # bounding-box width, pixels
    h: float            # bounding-box height, pixels


@dataclass
class RectifiedBoard:
    """The straightened, top-down board image (M1 -> M2)."""
    image: np.ndarray                          # BGR, shape (640, 640, 3)
    corners: list[tuple[float, float]]         # TL, TR, BR, BL in the ORIGINAL frame
    found: bool                                # False if no board was visible


# --------------------------------------------------------------------------
# M2
# --------------------------------------------------------------------------

@dataclass
class PositionMeta:
    """Everything in a FEN string that a single photo CANNOT tell us."""
    side_to_move: str = "w"   # "w" or "b"
    castling: str = "-"       # e.g. "KQkq", "Kq" or "-"
    en_passant: str = "-"     # e.g. "e3" or "-"
    halfmove: int = 0         # moves since last capture or pawn move (50-move rule)
    fullmove: int = 1         # starts at 1, +1 after each Black move


# --------------------------------------------------------------------------
# M3
# --------------------------------------------------------------------------

@dataclass
class SearchResult:
    """Statistics from one run of BFS / DFS / Greedy (M3)."""
    algorithm: str
    best_line: list[str]      # UCI moves, e.g. ["e2e4", "e7e5"]
    score: float
    visited: int
    max_frontier: int
    depth_reached: int
    runtime_ms: float


@dataclass
class EngineResult:
    """Stockfish's recommendation (M3)."""
    best_move_uci: str
    best_move_san: str
    eval_cp: int | None       # centipawns from White's view, None if mate
    mate_in: int | None
    pv: list[str]             # principal variation (UCI)
    depth: int


# --------------------------------------------------------------------------
# Whole-app state (kept in st.session_state by app.py)
# --------------------------------------------------------------------------

@dataclass
class AppState:
    """Each panel writes ONLY its own fields and reads the others."""
    # written by M1 (camera panel)
    rectified: RectifiedBoard | None = None
    detections: list[Detection] = field(default_factory=list)
    # written by M2 (position panel)
    board: Board | None = None
    meta: PositionMeta = field(default_factory=PositionMeta)
    rotation: int = 0
    fen: str | None = None
    fen_valid: bool = False
    # written by M3 (analysis panel)
    engine_result: EngineResult | None = None
    search_results: list[SearchResult] = field(default_factory=list)
