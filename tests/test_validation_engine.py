import chess

from chessvision.engine import find_stockfish, recommend_move
from chessvision.validation import game_state, validate_fen


def test_valid_start():
    ok, problems = validate_fen(chess.STARTING_FEN)
    assert ok and not problems


def test_missing_king():
    ok, problems = validate_fen("8/8/8/8/8/8/8/K7 w - - 0 1")
    assert not ok and any("Black has no king" in p for p in problems)


def test_pawn_on_back_rank_and_bad_castling():
    ok, problems = validate_fen("P3k3/8/8/8/8/8/8/4K3 w KQ - 0 1")
    assert not ok
    assert any("pawn" in p.lower() for p in problems)
    assert any("castling" in p.lower() for p in problems)


def test_malformed():
    ok, problems = validate_fen("not a fen")
    assert not ok and problems[0].startswith("Malformed")


def test_game_state():
    assert "Checkmate" in game_state("6k1/5ppp/8/8/8/8/8/3R2K1 b - - 0 1".replace("8/8/8/8/8/8/8/3R2K1", "8/8/8/8/8/8/8/6K1").replace("6k1", "3R2k1"))
    assert game_state(chess.STARTING_FEN) == "White to move."


def test_recommend_move_returns_legal_move():
    r = recommend_move("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", think_time=0.1)
    assert r.uci is not None
    assert chess.Move.from_uci(r.uci) in chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1").legal_moves
    if find_stockfish() is None:
        assert r.source == "alpha-beta"


def test_message_says_why_the_built_in_search_was_used(monkeypatch):
    import chessvision.engine as engine
    fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
    off = recommend_move(fen, fallback_depth=1, prefer_stockfish=False)
    assert off.source == "alpha-beta" and "switched off" in off.note
    monkeypatch.setattr(engine, "find_stockfish", lambda: None)
    missing = recommend_move(fen, fallback_depth=1)
    assert missing.source == "alpha-beta" and "not found" in missing.note
