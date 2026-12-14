from dataclasses import dataclass

import pytest

from chessvision.square_mapping import (ORIENTATIONS, build_board, cell_to_matrix, guess_orientation,
                                        matrix_to_cell, pixel_to_cell, pixel_to_square)


@dataclass
class D:
    symbol: str
    confidence: float
    box: tuple


def test_pixel_to_cell_bounds():
    assert pixel_to_cell(0, 0, 640) == (0, 0)
    assert pixel_to_cell(639.9, 639.9, 640) == (7, 7)
    assert pixel_to_cell(640, 10, 640) is None
    assert pixel_to_cell(-1, 10, 640) is None


def test_standard_orientation_squares():
    assert pixel_to_square(40, 600, 640, 0) == "a1"
    assert pixel_to_square(600, 40, 640, 0) == "h8"
    assert pixel_to_square(40, 600, 640, 180) == "h8"
    assert pixel_to_square(600, 600, 640, 90) == "a1"   # rank 1 on the right, a-file at bottom
    assert pixel_to_square(40, 40, 640, 270) == "a1"    # rank 1 on the left, a-file at top


@pytest.mark.parametrize("o", ORIENTATIONS)
def test_mapping_is_bijective_and_inverse(o):
    seen = set()
    for r in range(8):
        for c in range(8):
            m = cell_to_matrix(r, c, o)
            seen.add(m)
            assert matrix_to_cell(*m, o) == (r, c)
    assert len(seen) == 64


@pytest.mark.parametrize("o", ORIENTATIONS)
def test_h1_is_light_square_rule(o):
    # Bottom-right image cell is h1 (light) only for orientations 0 and 180's mirror a8 (light).
    r, c = cell_to_matrix(7, 7, o)
    light = (r + c) % 2 == 0
    assert light == (o in (0, 180))


def test_build_board_keeps_most_confident_per_square():
    dets = [D("Q", 0.9, (0, 560, 80, 640)), D("R", 0.6, (5, 565, 75, 635)), D("k", 0.8, (560, 0, 640, 80))]
    board, table, conflicts = build_board(dets, 640, 0)
    assert board[7][0] == "Q" and board[0][7] == "k"
    assert table["a1"].symbol == "Q"
    assert len(conflicts) == 1 and conflicts[0][0] == "a1"


def test_build_board_confidence_threshold():
    board, table, _ = build_board([D("Q", 0.2, (0, 560, 80, 640))], 640, 0, min_conf=0.5)
    assert not table


def test_guess_orientation():
    white_bottom = [D("P", 0.9, (x, 480, x + 60, 560)) for x in range(0, 640, 80)] + \
                   [D("p", 0.9, (x, 80, x + 60, 160)) for x in range(0, 640, 80)]
    assert guess_orientation(white_bottom, 640) == 0
    white_top = [D(d.symbol.swapcase(), d.confidence, d.box) for d in white_bottom]
    assert guess_orientation(white_top, 640) == 180
    assert guess_orientation(white_bottom, 640, light_bottom_right=False) in (90, 270)
