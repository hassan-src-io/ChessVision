"""Day 5 tests for pipeline.py using FAKE Module 1 functions (dependency injection)."""
import numpy as np

from chessvision.contracts import BOARD_PX, PositionMeta, RectifiedBoard
from chessvision.position.fen import START_FEN, fen_to_board
from chessvision.position.pipeline import run_pipeline, run_pipeline_detailed

from .conftest import dets_from_board, make_det

FRAME = np.zeros((480, 640, 3), np.uint8)          # a black "camera frame"


def fake_rectify_found(frame):
    return RectifiedBoard(np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8), [(0, 0)] * 4, True)


def fake_rectify_missing(frame):
    return RectifiedBoard(np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8), [], False)


def make_fake_detector(detections):
    def detect(image, conf=0.25):
        return detections
    return detect


def test_start_position_end_to_end():
    dets = dets_from_board(fen_to_board(START_FEN))
    board, fen, ok = run_pipeline(
        FRAME, rotation=0, meta=PositionMeta(castling="KQkq"),
        rectify_fn=fake_rectify_found, detect_fn=make_fake_detector(dets),
    )
    assert fen == START_FEN and ok
    assert board == fen_to_board(START_FEN)


def test_rotation_is_passed_through():
    dets = dets_from_board(fen_to_board(START_FEN), rotation=180)
    _, fen, ok = run_pipeline(FRAME, rotation=180, meta=PositionMeta(castling="KQkq"),
                              rectify_fn=fake_rectify_found, detect_fn=make_fake_detector(dets))
    assert fen == START_FEN and ok


def test_no_board_found():
    out = run_pipeline_detailed(FRAME, rectify_fn=fake_rectify_missing,
                                detect_fn=make_fake_detector([]))
    assert not out.ok and out.fen is None
    assert "No chessboard" in out.errors[0]


def test_invalid_position_reports_errors_and_conflicts():
    dets = [make_det("e1", "wK", 0.9), make_det("e1", "wQ", 0.5)]   # no black king + clash
    out = run_pipeline_detailed(FRAME, rectify_fn=fake_rectify_found,
                                detect_fn=make_fake_detector(dets))
    assert not out.ok
    assert any("Black king is missing" in e for e in out.errors)
    assert len(out.conflicts) == 1
    assert {"rectify", "detect", "map", "fen+validate", "total"} <= set(out.timings_ms)
