"""
chessvision/position/validate.py
================================
Checks that a FEN is a LEGAL chess position before Module 3 (search and
Stockfish) receives it. A detector mistake (two white kings, a pawn on the
first rank...) would otherwise crash or confuse the engine.

Two layers of checking
----------------------
1. FORMAT  : our own decoder (fen.parse_fen) - 8 ranks, 8 squares each,
             valid letters, valid fields.
2. LEGALITY: python-chess. chess.Board(fen).status() returns a BIT FLAG
             integer. Each problem sets one bit, e.g.
                 STATUS_NO_WHITE_KING     = 0b...0010
                 STATUS_PAWNS_ON_BACKRANK = 0b...1000...
             We test each bit with the bitwise AND operator (status & flag)
             and turn every set bit into a readable message.

Why use a library here?
-----------------------
Full chess legality (impossible checks, castling rights, en passant) is a
large, well-solved problem. The project's own work is the FEN encoder and
decoder; python-chess is used as a trusted VALIDATOR, and we say so openly.
"""
from __future__ import annotations

import chess

from chessvision.position.fen import FenError, parse_fen

# Bit flag -> message the user will see in the UI.
# (python-chess flag, readable message)
STATUS_MESSAGES: list[tuple[int, str]] = [
    (chess.STATUS_EMPTY, "The board is empty."),
    (chess.STATUS_NO_WHITE_KING, "White king is missing."),
    (chess.STATUS_NO_BLACK_KING, "Black king is missing."),
    (chess.STATUS_TOO_MANY_KINGS, "There is more than one king of the same colour."),
    (chess.STATUS_TOO_MANY_WHITE_PAWNS, "White has more than 8 pawns."),
    (chess.STATUS_TOO_MANY_BLACK_PAWNS, "Black has more than 8 pawns."),
    (chess.STATUS_PAWNS_ON_BACKRANK, "A pawn is on the first or eighth rank."),
    (chess.STATUS_TOO_MANY_WHITE_PIECES, "White has more than 16 pieces."),
    (chess.STATUS_TOO_MANY_BLACK_PIECES, "Black has more than 16 pieces."),
    (chess.STATUS_BAD_CASTLING_RIGHTS,
     "Castling rights do not match the king and rook positions."),
    (chess.STATUS_INVALID_EP_SQUARE, "The en passant square is not possible in this position."),
    (chess.STATUS_OPPOSITE_CHECK,
     "The side that is NOT to move is in check (wrong side to move, or a misread piece)."),
    (chess.STATUS_TOO_MANY_CHECKERS, "The king is attacked by too many pieces at once."),
    (chess.STATUS_IMPOSSIBLE_CHECK, "This check could not happen in a real game."),
]


def status_to_messages(status: int) -> list[str]:
    """Turn a python-chess status bit field into a list of messages."""
    return [msg for flag, msg in STATUS_MESSAGES if status & flag]


def validate_fen(fen: str) -> tuple[bool, list[str]]:
    """CONTRACT FUNCTION: FEN -> (ok, errors).

    ok is True only if the FEN is well-formed AND a legal chess position.
    errors is a list of readable strings (empty when ok is True).
    """
    # ---- Layer 1: our own format check --------------------------------
    try:
        parse_fen(fen)
    except FenError as exc:
        return False, [f"Format error: {exc}"]

    # ---- Layer 2: chess legality via python-chess ---------------------
    try:
        board = chess.Board(fen)
    except ValueError as exc:          # should be rare after layer 1
        return False, [f"Format error: {exc}"]

    errors = status_to_messages(board.status())
    return (len(errors) == 0), errors


def game_status(fen: str) -> str | None:
    """Extra information for a VALID position: checkmate, stalemate, check."""
    board = chess.Board(fen)
    if board.is_checkmate():
        return "Checkmate"
    if board.is_stalemate():
        return "Stalemate"
    if board.is_insufficient_material():
        return "Draw (insufficient material)"
    if board.is_check():
        return "Check"
    return None
