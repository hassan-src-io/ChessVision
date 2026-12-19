"""End-to-end recognition: camera image -> rectified board -> pieces -> FEN."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

from .board_detection import detect_and_warp, light_square_parity, warp_board
from .detector import BaseDetector, Detection
from .fen import BoardMatrix, board_to_placement, square_name
from .square_mapping import base_anchor, build_board, cell_to_matrix, guess_orientation, one_king_per_side, project_points


@dataclass
class PipelineResult:
    ok: bool
    message: str = ""
    corners: Optional[np.ndarray] = None
    warped: Optional[np.ndarray] = None
    detections: List[Detection] = field(default_factory=list)
    board: Optional[BoardMatrix] = None
    table: Dict[str, Detection] = field(default_factory=dict)
    conflicts: list = field(default_factory=list)
    orientation: int = 0
    placement: str = ""
    timings_ms: Dict[str, float] = field(default_factory=dict)
    photo_detections: List[Detection] = field(default_factory=list)   # boxes in the raw photo


def analyze(image: np.ndarray, detector: BaseDetector, *, corners: Optional[np.ndarray] = None,
            orientation: Union[str, int] = "auto", conf: float = 0.35, size: int = 640,
            rectified: bool = False, refine: bool = True) -> PipelineResult:
    t0 = time.perf_counter()
    timings: Dict[str, float] = {}
    if rectified:
        warped = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    else:
        warped, corners = detect_and_warp(image, size=size, corners=corners, refine=refine)
        if warped is None:
            return PipelineResult(False, "Board not found. Adjust the camera, or set the corners manually.")
    timings["board_detection"] = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    photo_dets: List[Detection] = []
    anchors = None
    if detector.input == "photo" and not rectified:
        # 3-D pieces: detect in the photo, then project each piece's base onto the board.
        _, H = warp_board(image, corners, size)
        photo_dets = detector.detect(image, conf=conf)
        anchors = project_points([base_anchor(d.box) for d in photo_dets], H)
        r = size / 32.0
        dets = [replace(d, box=(x - r, y - r, x + r, y + r)) for d, (x, y) in zip(photo_dets, anchors)]
        dets = one_king_per_side(dets, size)
        photo_dets = [replace(p, symbol=d.symbol, corrected_from=d.corrected_from)
                      for p, d in zip(photo_dets, dets)]
    else:
        dets = detector.detect(warped, conf=conf)
    timings["piece_detection"] = (time.perf_counter() - t1) * 1000

    if orientation == "auto":
        orient = guess_orientation(dets, size, light_square_parity(warped))
    else:
        orient = int(orientation)
    board, table, conflicts = build_board(dets, size, orient, min_conf=conf)
    timings["total"] = (time.perf_counter() - t0) * 1000
    return PipelineResult(True, "", corners, warped, dets, board, table, conflicts, orient,
                          board_to_placement(board), timings, photo_dets)


# ------------------------------------------------------------------- drawing
_WHITE_COLOR = (40, 200, 255)
_BLACK_COLOR = (255, 80, 40)


def draw_corners(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    out = image.copy()
    pts = corners.astype(np.int32).reshape(-1, 1, 2)
    t = max(2, image.shape[1] // 300)
    cv2.polylines(out, [pts], True, (0, 255, 0), t)
    for label, (x, y) in zip(("TL", "TR", "BR", "BL"), corners):
        cv2.circle(out, (int(x), int(y)), 3 * t, (0, 0, 255), -1)
        cv2.putText(out, label, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t,
                    (0, 0, 255), max(1, t // 2))
    return out


def draw_detections(image: np.ndarray, dets: List[Detection]) -> np.ndarray:
    """Draw piece boxes on the raw photo (used by the photo detector)."""
    out = image.copy()
    t = max(2, image.shape[1] // 400)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = _WHITE_COLOR if d.symbol.isupper() else _BLACK_COLOR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, t)
        cv2.putText(out, f"{d.symbol} {d.confidence:.2f}", (x1 + 2, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * t, color, max(1, t // 2), cv2.LINE_AA)
    return out


def annotate(warped: np.ndarray, dets: List[Detection], orientation: int = 0,
             show_grid: bool = True) -> np.ndarray:
    out = warped.copy()
    size = out.shape[0]
    c = size / 8.0
    if show_grid:
        for i in range(9):
            p = int(round(i * c))
            cv2.line(out, (p, 0), (p, size), (0, 200, 0), 1)
            cv2.line(out, (0, p), (size, p), (0, 200, 0), 1)
        for r in range(8):
            for col in range(8):
                name = square_name(*cell_to_matrix(r, col, orientation))
                cv2.putText(out, name, (int(col * c) + 2, int((r + 1) * c) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 160, 0), 1)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = _WHITE_COLOR if d.symbol.isupper() else _BLACK_COLOR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"{d.symbol} {d.confidence:.2f}", (x1 + 2, y1 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out
