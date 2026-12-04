"""
Shared test helpers for Module 2.

pytest automatically loads conftest.py, so every test file in
tests/position/ can use the fixtures defined here without importing them.

We build FAKE detections, so Module 2 can be tested without a camera,
without YOLO and without waiting for Module 1.
"""
from pathlib import Path

import pytest

from chessvision.contracts import SQUARE_PX, Detection
from chessvision.position.mapping import square_center_px

FIXTURES = Path(__file__).parent / "fixtures"


def make_det(square: str, cls: str, conf: float = 0.9, rotation: int = 0,
             w: float = 60.0, h: float = 60.0, dx: float = 0.0, dy: float = 0.0) -> Detection:
    """A fake Detection whose box is centred on `square` (plus an optional offset)."""
    cx, cy = square_center_px(square, rotation)
    return Detection(cls=cls, confidence=conf, cx=cx + dx, cy=cy + dy, w=w, h=h)


def dets_from_board(board, rotation: int = 0, conf: float = 0.9) -> list[Detection]:
    """Turn a known Board into fake detections (one per piece), sorted by confidence."""
    from chessvision.position.board import iter_squares
    dets = [make_det(sq, board[r][c], conf, rotation)
            for r, c, sq in iter_squares() if board[r][c] is not None]
    return sorted(dets, key=lambda d: d.confidence, reverse=True)


@pytest.fixture
def det_factory():
    """Lets a test call det_factory('e4', 'wP', 0.8)."""
    return make_det


@pytest.fixture
def fixture_fens() -> list[str]:
    """All FEN strings from fixtures/fens.txt (blank lines and # comments skipped)."""
    path = FIXTURES / "fens.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


__all__ = ["make_det", "dets_from_board", "SQUARE_PX"]
