"""Day 4 tests for meta.py (defaults, castling suggestion, en passant check)."""
import pytest

from chessvision.contracts import PositionMeta
from chessvision.position.board import empty_board, set_piece
from chessvision.position.fen import START_FEN, fen_to_board
from chessvision.position.meta import (
    default_meta, is_valid_en_passant, meta_with_suggested_castling,
    normalize_castling, suggest_castling, validate_meta,
)


def test_default_meta():
    assert default_meta() == PositionMeta("w", "-", "-", 0, 1)


def test_castling_start_position():
    assert suggest_castling(fen_to_board(START_FEN)) == "KQkq"


def test_castling_after_both_sides_castled():
    fen = "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w - - 1 6"
    assert suggest_castling(fen_to_board(fen)) == "-"


def test_castling_partial():
    b = empty_board()
    set_piece(b, "e1", "wK"); set_piece(b, "h1", "wR")      # only white king-side
    set_piece(b, "e8", "bK"); set_piece(b, "a8", "bR")      # only black queen-side
    assert suggest_castling(b) == "Kq"


def test_meta_with_suggested_castling_returns_copy():
    original = PositionMeta(side_to_move="b")
    updated = meta_with_suggested_castling(fen_to_board(START_FEN), original)
    assert updated.castling == "KQkq" and updated.side_to_move == "b"
    assert original.castling == "-"                         # original untouched


@pytest.mark.parametrize("text, expected", [("qkQK", "KQkq"), ("", "-"), ("-", "-"),
                                            ("KxK", "K"), (None, "-")])
def test_normalize_castling(text, expected):
    assert normalize_castling(text) == expected


@pytest.mark.parametrize("sq, side, ok", [
    ("-", "w", True), ("e3", "b", True), ("d6", "w", True),
    ("e3", "w", False), ("d6", "b", False), ("e4", "b", False), ("z3", "b", False), ("e", "w", False),
])
def test_en_passant_format(sq, side, ok):
    assert is_valid_en_passant(sq, side) is ok


def test_validate_meta():
    assert validate_meta(PositionMeta()) == []
    bad = PositionMeta(side_to_move="x", castling="qK", en_passant="e5", halfmove=-1, fullmove=0)
    assert len(validate_meta(bad)) == 5
