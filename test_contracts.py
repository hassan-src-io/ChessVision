"""Day 1 smoke tests: the shared contract imports and has the agreed shape."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from chessvision.contracts import (
    BOARD_PX, PIECES, SQUARE_PX, AppState, Detection, PositionMeta, RectifiedBoard,
)


def test_constants():
    assert BOARD_PX == 640
    assert SQUARE_PX == 80
    assert len(PIECES) == 12
    assert len(set(PIECES)) == 12          # no duplicates
    assert PIECES[0] == "wP" and PIECES[-1] == "bK"


def test_detection_is_frozen():
    d = Detection("wQ", 0.9, 100.0, 100.0, 60.0, 70.0)
    with pytest.raises(FrozenInstanceError):
        d.cls = "bQ"                        # cannot change a frozen dataclass


def test_position_meta_defaults():
    m = PositionMeta()
    assert (m.side_to_move, m.castling, m.en_passant, m.halfmove, m.fullmove) == ("w", "-", "-", 0, 1)


def test_rectified_board():
    rb = RectifiedBoard(np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8), [(0, 0)] * 4, True)
    assert rb.image.shape == (640, 640, 3)


def test_app_state_lists_are_independent():
    # default_factory means each AppState gets its OWN list (a classic Python trap)
    a, b = AppState(), AppState()
    a.detections.append(Detection("wK", 1.0, 0, 0, 1, 1))
    assert b.detections == []
    assert a.fen is None and a.fen_valid is False and a.rotation == 0
