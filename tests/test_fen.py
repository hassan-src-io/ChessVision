import random

import chess
import pytest

from chessvision.fen import (PositionMeta, board_to_fen, board_to_placement, empty_board,
                             placement_to_board, plausible_castling, square_name, square_to_rc)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_start_position_roundtrip():
    board = placement_to_board(START)
    assert board[0][4] == "k" and board[7][4] == "K" and board[4][4] is None
    assert board_to_placement(board) == START


def test_empty_board():
    assert board_to_placement(empty_board()) == "8/8/8/8/8/8/8/8"


def test_matches_python_chess_on_random_games():
    rng = random.Random(7)
    for _ in range(50):
        b = chess.Board()
        for _ in range(rng.randint(0, 60)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        assert board_to_placement(placement_to_board(b.board_fen())) == b.board_fen()


def test_full_fen_with_metadata():
    board = placement_to_board(START)
    meta = PositionMeta("b", "Kq", "e3", 0, 1)
    fen = board_to_fen(board, meta)
    assert fen == START + " b Kq e3 0 1"
    assert chess.Board(fen).turn == chess.BLACK


def test_castling_order_normalised():
    assert PositionMeta(castling="qK").to_fields().split()[1] == "Kq"
    assert PositionMeta(castling="").to_fields().split()[1] == "-"


@pytest.mark.parametrize("bad", ["8/8/8", "9/8/8/8/8/8/8/8", "7/8/8/8/8/8/8/8", "x7/8/8/8/8/8/8/8",
                                 "ppppppppp/8/8/8/8/8/8/8"])
def test_invalid_placements(bad):
    with pytest.raises(ValueError):
        placement_to_board(bad)


def test_invalid_symbol_rejected():
    b = empty_board()
    b[0][0] = "X"
    with pytest.raises(ValueError):
        board_to_placement(b)


def test_square_names():
    assert square_name(0, 0) == "a8" and square_name(7, 7) == "h1"
    assert square_to_rc("e4") == (4, 4)


def test_plausible_castling():
    assert plausible_castling(placement_to_board(START)) == "KQkq"
    assert plausible_castling(placement_to_board("4k3/8/8/8/8/8/8/R3K3")) == "Q"
