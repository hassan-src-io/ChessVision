"""Position validation with python-chess, translated into readable messages."""

from __future__ import annotations

from typing import List, Tuple

import chess

_STATUS_MESSAGES = [
    (chess.STATUS_NO_WHITE_KING, "White has no king."),
    (chess.STATUS_NO_BLACK_KING, "Black has no king."),
    (chess.STATUS_TOO_MANY_KINGS, "More than one king of a colour."),
    (chess.STATUS_TOO_MANY_WHITE_PAWNS, "White has more than 8 pawns."),
    (chess.STATUS_TOO_MANY_BLACK_PAWNS, "Black has more than 8 pawns."),
    (chess.STATUS_PAWNS_ON_BACKRANK, "A pawn is on the first or last rank."),
    (chess.STATUS_TOO_MANY_WHITE_PIECES, "White has more than 16 pieces."),
    (chess.STATUS_TOO_MANY_BLACK_PIECES, "Black has more than 16 pieces."),
    (chess.STATUS_BAD_CASTLING_RIGHTS, "Castling rights don't match king/rook placement."),
    (chess.STATUS_INVALID_EP_SQUARE, "En-passant square is not possible."),
    (chess.STATUS_OPPOSITE_CHECK, "The side NOT to move is in check (wrong side to move?)."),
    (chess.STATUS_EMPTY, "The board is empty."),
    (chess.STATUS_RACE_CHECK, "Both kings are in check / race position."),
    (chess.STATUS_RACE_OVER, "Race already over."),
    (chess.STATUS_RACE_MATERIAL, "Race material mismatch."),
    (chess.STATUS_TOO_MANY_CHECKERS, "Too many pieces are giving check."),
    (chess.STATUS_IMPOSSIBLE_CHECK, "The check configuration is impossible."),
]


def validate_fen(fen: str) -> Tuple[bool, List[str]]:
    """Return (is_valid, problems). Never raises on malformed input."""
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return False, [f"Malformed FEN: {exc}"]
    status = board.status()
    problems = [msg for flag, msg in _STATUS_MESSAGES if status & flag]
    if not problems and not board.is_valid():
        problems.append("Position is not valid.")
    return not problems, problems


def game_state(fen: str) -> str:
    board = chess.Board(fen)
    if board.is_checkmate():
        return "Checkmate - " + ("Black" if board.turn else "White") + " wins."
    if board.is_stalemate():
        return "Stalemate."
    if board.is_insufficient_material():
        return "Draw by insufficient material."
    if board.is_check():
        return ("White" if board.turn else "Black") + " to move and in check."
    return ("White" if board.turn else "Black") + " to move."
