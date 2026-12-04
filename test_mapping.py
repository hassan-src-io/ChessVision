"""Day 2 tests for mapping.py (pixels -> squares, rotation, conflicts)."""
import pytest

from chessvision.position.board import get_piece, iter_squares
from chessvision.position.mapping import (
    VALID_ROTATIONS, anchor_point, board_rc_to_image_rc, confidence_grid,
    image_rc_to_board_rc, map_to_board, pixel_to_square, square_center_px,
)

from .conftest import make_det


@pytest.mark.parametrize("rotation", VALID_ROTATIONS)
def test_all_64_square_centres_for_every_rotation(rotation):
    """The 'must be done' check from the plan: 64 squares x 4 rotations."""
    for _, _, sq in iter_squares():
        x, y = square_center_px(sq, rotation)
        assert pixel_to_square(x, y, rotation) == sq


@pytest.mark.parametrize("rotation", VALID_ROTATIONS)
def test_rotation_functions_are_inverses(rotation):
    for r, c, _ in iter_squares():
        assert image_rc_to_board_rc(*board_rc_to_image_rc(r, c, rotation), rotation) == (r, c)


@pytest.mark.parametrize("rotation, top_left", [(0, "a8"), (90, "a1"), (180, "h1"), (270, "h8")])
def test_top_left_pixel_per_rotation(rotation, top_left):
    assert pixel_to_square(5, 5, rotation) == top_left


def test_integer_division_edges():
    assert pixel_to_square(79.9, 0) == "a8"    # still first column
    assert pixel_to_square(80, 0) == "b8"      # 80 // 80 = 1 -> next column
    assert pixel_to_square(639, 639) == "h1"
    assert pixel_to_square(640, 10) is None    # off the board
    assert pixel_to_square(-1, 10) is None


def test_bad_rotation():
    with pytest.raises(ValueError):
        pixel_to_square(10, 10, rotation=45)


def test_map_simple_position():
    dets = [make_det("e1", "wK", 0.95), make_det("e8", "bK", 0.93), make_det("d1", "wQ", 0.9)]
    board, conflicts = map_to_board(dets)
    assert get_piece(board, "e1") == "wK"
    assert get_piece(board, "e8") == "bK"
    assert get_piece(board, "d1") == "wQ"
    assert conflicts == []
    assert sum(cell is not None for row in board for cell in row) == 3


def test_two_pieces_on_one_square_keeps_higher_confidence():
    low = make_det("e4", "wB", 0.40)
    high = make_det("e4", "wP", 0.85, dx=5)
    for order in ([low, high], [high, low]):          # order must not matter
        board, conflicts = map_to_board(order)
        assert get_piece(board, "e4") == "wP"
        assert len(conflicts) == 1
        assert conflicts[0].kept is high and conflicts[0].dropped is low
        assert "e4" in conflicts[0].describe()


def test_detection_off_board_is_ignored():
    from chessvision.contracts import Detection
    board, conflicts = map_to_board([Detection("wP", 0.9, 700, 700, 50, 50)])
    assert all(cell is None for row in board for cell in row)


def test_map_with_rotation_180():
    # Photo taken from Black's side: the white king (e1) appears near the TOP.
    dets = [make_det("e1", "wK", rotation=180)]
    board, _ = map_to_board(dets, rotation=180)
    assert get_piece(board, "e1") == "wK"
    # Reading the same detection with the wrong rotation gives the mirrored square.
    wrong, _ = map_to_board(dets, rotation=0)
    assert get_piece(wrong, "d8") == "wK"


def test_anchor_ratio_moves_point_down():
    d = make_det("e4", "wQ", h=160)       # tall box
    x, y_centre = anchor_point(d, 0.5)
    _, y_low = anchor_point(d, 0.75)
    assert y_centre == d.cy and y_low > y_centre


def test_tall_piece_lower_anchor_fixes_square():
    # A tall queen standing on e4 whose box sticks up into e5: the centre is in e5.
    cx, cy = square_center_px("e4")
    from chessvision.contracts import Detection
    det = Detection("wQ", 0.9, cx, cy - 50, 60, 130)   # box from cy-115 to cy+15
    assert get_piece(map_to_board([det], anchor_ratio=0.5)[0], "e5") == "wQ"
    assert get_piece(map_to_board([det], anchor_ratio=0.85)[0], "e4") == "wQ"


def test_confidence_grid():
    grid = confidence_grid([make_det("a8", "bR", 0.7)])
    assert grid[0][0] == 0.7 and grid[7][7] is None
