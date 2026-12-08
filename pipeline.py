"""
chessvision/position/pipeline.py
================================
Runs the whole recognition pipeline, from a camera frame to a validated FEN:

    frame
      -> rectify_board(frame)            [M1]  straighten the board, 640x640
      -> detect_pieces(image, conf)      [M1]  YOLO -> list[Detection]
      -> map_to_board(dets, rotation)    [M2]  pixels -> 8x8 board
      -> board_to_fen(board, meta)       [M2]  board -> FEN (run-length encoding)
      -> validate_fen(fen)               [M2]  legal position?

AI LINK
-------
This is where the model's PERCEPTION output (boxes with confidences) becomes
a SYMBOLIC state (a FEN string) that search algorithms can reason about.

Dependency injection (why rectify_fn / detect_fn are parameters)
---------------------------------------------------------------
By default we use Module 1's real functions. Tests pass FAKE functions
instead, so the pipeline can be tested with no camera, no YOLO weights and
no waiting for Module 1. The import of Module 1 is done lazily (inside a
function) so this file still imports before Module 1 is merged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from chessvision.contracts import Board, Detection, PositionMeta, RectifiedBoard
from chessvision.position.board import empty_board
from chessvision.position.fen import board_to_fen
from chessvision.position.mapping import DEFAULT_ANCHOR_RATIO, Conflict, map_to_board
from chessvision.position.validate import validate_fen

RectifyFn = Callable[[np.ndarray], RectifiedBoard]
DetectFn = Callable[..., list[Detection]]


@dataclass
class PipelineOutput:
    """Everything the pipeline produced (more detail than run_pipeline's tuple)."""
    rectified: RectifiedBoard | None = None
    detections: list[Detection] = field(default_factory=list)
    board: Board = field(default_factory=empty_board)
    conflicts: list[Conflict] = field(default_factory=list)
    fen: str | None = None
    ok: bool = False
    errors: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)   # stage -> milliseconds


def load_vision_functions() -> tuple[RectifyFn, DetectFn]:
    """Import Module 1's functions. Raises a clear error if M1 is not merged yet."""
    try:
        from chessvision.vision.detector import detect_pieces
        from chessvision.vision.rectify import rectify_board
    except ImportError as exc:
        raise RuntimeError(
            "Module 1 (vision) is not available yet: "
            f"{exc}. Pass rectify_fn/detect_fn, or merge M1 first."
        ) from exc
    return rectify_board, detect_pieces


def run_pipeline_detailed(
    frame: np.ndarray,
    rotation: int = 0,
    meta: PositionMeta | None = None,
    conf: float = 0.25,
    anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
    rectify_fn: RectifyFn | None = None,
    detect_fn: DetectFn | None = None,
) -> PipelineOutput:
    """Run every stage, timing each one. Never raises for a missing board."""
    if rectify_fn is None or detect_fn is None:
        real_rectify, real_detect = load_vision_functions()
        rectify_fn = rectify_fn or real_rectify
        detect_fn = detect_fn or real_detect
    meta = meta or PositionMeta()
    out = PipelineOutput()

    # ---- Stage 1: rectify (M1) ----
    t0 = time.perf_counter()
    out.rectified = rectify_fn(frame)
    out.timings_ms["rectify"] = (time.perf_counter() - t0) * 1000
    if out.rectified is None or not out.rectified.found:
        out.errors = ["No chessboard found in the image."]
        return out

    # ---- Stage 2: detect (M1) ----
    t0 = time.perf_counter()
    out.detections = detect_fn(out.rectified.image, conf=conf)
    out.timings_ms["detect"] = (time.perf_counter() - t0) * 1000

    # ---- Stage 3: map to squares (M2) ----
    t0 = time.perf_counter()
    out.board, out.conflicts = map_to_board(out.detections, rotation, anchor_ratio)
    out.timings_ms["map"] = (time.perf_counter() - t0) * 1000

    # ---- Stage 4 + 5: FEN and validation (M2) ----
    t0 = time.perf_counter()
    out.fen = board_to_fen(out.board, meta)
    out.ok, out.errors = validate_fen(out.fen)
    out.timings_ms["fen+validate"] = (time.perf_counter() - t0) * 1000

    out.timings_ms["total"] = sum(out.timings_ms.values())
    return out


def run_pipeline(
    frame: np.ndarray,
    rotation: int = 0,
    meta: PositionMeta | None = None,
    **kwargs,
) -> tuple[Board, str | None, bool]:
    """CONTRACT FUNCTION: frame -> (Board, fen, ok)."""
    out = run_pipeline_detailed(frame, rotation, meta, **kwargs)
    return out.board, out.fen, out.ok
