"""Day 4 tests for validate.py: each error type has its own test."""
import pytest

from chessvision.position.fen import START_FEN
from chessvision.position.validate import game_status, validate_fen


def assert_error(fen, fragment):
    ok, errors = validate_fen(fen)
    assert not ok
    assert any(fragment.lower() in e.lower() for e in errors), errors


def test_start_position_is_valid():
    assert validate_fen(START_FEN) == (True, [])


def test_all_real_game_fixtures_are_valid(fixture_fens):
    for fen in fixture_fens:
        if fen.startswith("8/8/8/8/8/8/8/8"):
            continue                       # the empty board is the deliberate invalid one
        ok, errors = validate_fen(fen)
        assert ok, (fen, errors)


# ---- one test per error type (the plan asks for at least 6) ----

def test_format_error():
    assert_error("8/8/8/8/8/8/8 w - - 0 1", "format error")

def test_empty_board():
    assert_error("8/8/8/8/8/8/8/8 w - - 0 1", "empty")

def test_missing_white_king():
    assert_error("4k3/8/8/8/8/8/8/8 w - - 0 1", "white king is missing")

def test_missing_black_king():
    assert_error("8/8/8/8/8/8/8/4K3 w - - 0 1", "black king is missing")

def test_two_kings_same_colour():
    assert_error("kk6/8/8/8/8/8/8/4K3 w - - 0 1", "more than one king")

def test_pawn_on_back_rank():
    assert_error("P3k3/8/8/8/8/8/8/4K3 w - - 0 1", "first or eighth rank")

def test_too_many_pawns():
    assert_error("4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1", "more than 8 pawns")

def test_bad_castling_rights():
    assert_error("4k3/8/8/8/8/8/8/4K3 w KQ - 0 1", "castling")

def test_bad_en_passant_square():
    assert_error("4k3/8/8/8/8/8/8/4K3 w - e6 0 1", "en passant")

def test_opponent_in_check():
    # White queen gives check to the black king, but it is WHITE to move: impossible.
    assert_error("4k3/4Q3/8/8/8/8/8/4K3 w - - 0 1", "not to move is in check")


@pytest.mark.parametrize("fen, expected", [
    (START_FEN, None),
    ("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4", "Checkmate"),
    ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "Stalemate"),
    ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "Draw (insufficient material)"),
])
def test_game_status(fen, expected):
    assert game_status(fen) == expected
