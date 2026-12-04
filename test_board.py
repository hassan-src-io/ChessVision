"""Day 2 tests for board.py (the 8x8 matrix)."""
import pytest

from chessvision.position.board import (
    copy_board, empty_board, get_piece, iter_squares, piece_counts,
    rc_to_square, set_piece, square_to_rc,
)


def test_empty_board_shape_and_independent_rows():
    b = empty_board()
    assert len(b) == 8 and all(len(row) == 8 for row in b)
    assert all(cell is None for row in b for cell in row)
    b[0][0] = "bR"
    assert b[1][0] is None          # rows are NOT shared references


@pytest.mark.parametrize("sq, rc", [("a8", (0, 0)), ("h8", (0, 7)), ("a1", (7, 0)),
                                    ("h1", (7, 7)), ("e4", (4, 4)), ("d5", (3, 3))])
def test_square_to_rc_known_values(sq, rc):
    assert square_to_rc(sq) == rc
    assert rc_to_square(*rc) == sq


def test_all_64_squares_round_trip():
    names = [sq for _, _, sq in iter_squares()]
    assert len(names) == 64 and len(set(names)) == 64
    for r, c, sq in iter_squares():
        assert square_to_rc(sq) == (r, c)


@pytest.mark.parametrize("bad", ["", "e", "e9", "i1", "e44", "00", None])
def test_bad_square_names(bad):
    with pytest.raises(ValueError):
        square_to_rc(bad)


def test_rc_out_of_range():
    with pytest.raises(ValueError):
        rc_to_square(8, 0)


def test_get_set_and_copy():
    b = empty_board()
    set_piece(b, "e1", "wK")
    assert get_piece(b, "e1") == "wK"
    c = copy_board(b)
    set_piece(c, "e1", None)
    assert get_piece(b, "e1") == "wK"    # original unchanged
    with pytest.raises(ValueError):
        set_piece(b, "e2", "xX")          # unknown piece code


def test_piece_counts():
    b = empty_board()
    set_piece(b, "a2", "wP"); set_piece(b, "b2", "wP"); set_piece(b, "e8", "bK")
    counts = piece_counts(b)
    assert counts["wP"] == 2 and counts["bK"] == 1 and counts["wQ"] == 0
