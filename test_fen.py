"""Day 3 tests for fen.py (our own encoder and decoder)."""
import pytest

from chessvision.contracts import PositionMeta
from chessvision.position.board import empty_board, get_piece, set_piece
from chessvision.position.fen import (
    FEN_TO_PIECE, PIECE_TO_FEN, START_FEN, FenError, board_to_fen, board_to_placement,
    encode_rank, fen_to_board, parse_fen,
)


def test_piece_tables_are_inverse():
    assert PIECE_TO_FEN["wP"] == "P" and PIECE_TO_FEN["bN"] == "n"
    assert all(FEN_TO_PIECE[v] == k for k, v in PIECE_TO_FEN.items())


@pytest.mark.parametrize("row, expected", [
    ([None] * 8, "8"),
    (["wR", "wN", "wB", "wQ", "wK", "wB", "wN", "wR"], "RNBQKBNR"),
    ([None, None, None, None, "wP", None, None, None], "4P3"),
    (["bK"] + [None] * 7, "k7"),
    ([None] * 7 + ["wK"], "7K"),
    (["bP", None, "bP", None, None, "bP", None, "bP"], "p1p2p1p"),
])
def test_run_length_encoding_of_one_rank(row, expected):
    assert encode_rank(row) == expected


def test_start_position_encodes_exactly():
    board = fen_to_board(START_FEN)
    assert get_piece(board, "e1") == "wK" and get_piece(board, "d8") == "bQ"
    assert board_to_fen(board, PositionMeta(castling="KQkq")) == START_FEN


def test_empty_board():
    assert board_to_placement(empty_board()) == "8/8/8/8/8/8/8/8"


def test_round_trip_all_fixtures(fixture_fens):
    """decode -> encode must give back exactly the same string."""
    assert len(fixture_fens) >= 10
    for fen in fixture_fens:
        board, meta = parse_fen(fen)
        assert board_to_fen(board, meta) == fen


def test_board_round_trip():
    b = empty_board()
    set_piece(b, "e4", "wP"); set_piece(b, "g8", "bK"); set_piece(b, "a1", "wR")
    assert fen_to_board(board_to_fen(b)) == b


def test_placement_only_gets_default_metadata():
    board, meta = parse_fen("8/8/8/8/8/8/8/8")
    assert meta == PositionMeta()


@pytest.mark.parametrize("bad", [
    "",                                              # empty
    "8/8/8/8/8/8/8",                                 # only 7 ranks
    "9/8/8/8/8/8/8/8 w - - 0 1",                     # digit 9
    "8/8/8/8/8/8/8/7 w - - 0 1",                     # rank with 7 squares
    "8/8/8/8/8/8/8/8P w - - 0 1",                    # rank with 9 squares
    "8/8/8/8/8/8/8/7X w - - 0 1",                    # unknown letter
    "8/8/8/8/8/8/8/8 x - - 0 1",                     # bad side to move
    "8/8/8/8/8/8/8/8 w KX - 0 1",                    # bad castling
    "8/8/8/8/8/8/8/8 w - e5 0 1",                    # en passant on wrong rank
    "8/8/8/8/8/8/8/8 w - - a 1",                     # non-number clock
    "8/8/8/8/8/8/8/8 w - - 0 0",                     # fullmove must be >= 1
    "8/8/8/8/8/8/8/8 w - - 0 1 extra",               # too many fields
])
def test_decoder_rejects_bad_fen(bad):
    with pytest.raises(FenError):
        parse_fen(bad)
