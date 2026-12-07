"""
chessvision/position/meta.py
============================
Metadata that ONE photo cannot tell us:
side to move, castling rights, en passant square and the two move clocks.

A photo only shows where the pieces are. It cannot show whose turn it is,
whether the king has moved before, or whether the last move was a two-square
pawn push. So the user chooses these values in the UI, and this module gives
sensible DEFAULTS and SUGGESTIONS.

Castling suggestion (a simple rule-based check)
-----------------------------------------------
White can only still castle king-side ("K") if the white king is on e1 AND
a white rook is on h1. We cannot know if they moved and came back, so this
is a SUGGESTION of what is possible, not a certainty.
    K : wK on e1 and wR on h1        Q : wK on e1 and wR on a1
    k : bK on e8 and bR on h8        q : bK on e8 and bR on a8
"""
from __future__ import annotations

from dataclasses import replace

from chessvision.contracts import Board, PositionMeta
from chessvision.position.board import get_piece

# (castling letter, king square, king piece, rook square, rook piece)
CASTLING_RULES = [
    ("K", "e1", "wK", "h1", "wR"),
    ("Q", "e1", "wK", "a1", "wR"),
    ("k", "e8", "bK", "h8", "bR"),
    ("q", "e8", "bK", "a8", "bR"),
]


def default_meta() -> PositionMeta:
    """White to move, no castling, no en passant, clocks 0 and 1."""
    return PositionMeta()


def suggest_castling(board: Board) -> str:
    """Castling rights that are POSSIBLE given where kings and rooks stand."""
    rights = "".join(
        letter
        for letter, k_sq, k_piece, r_sq, r_piece in CASTLING_RULES
        if get_piece(board, k_sq) == k_piece and get_piece(board, r_sq) == r_piece
    )
    return rights or "-"


def normalize_castling(text: str) -> str:
    """Clean user input: keep only K, Q, k, q, once each, in standard order."""
    kept = [ch for ch in "KQkq" if ch in (text or "")]
    return "".join(kept) or "-"


def is_valid_en_passant(square: str, side_to_move: str) -> bool:
    """Format check for the en passant field.

    After a WHITE double pawn push it is Black's move and the target square is
    on rank 3 (e.g. e3). After a BLACK double push it is White's move and the
    square is on rank 6 (e.g. d6).
    """
    if square == "-":
        return True
    if len(square) != 2 or square[0] not in "abcdefgh":
        return False
    return square[1] == ("6" if side_to_move == "w" else "3")


def validate_meta(meta: PositionMeta) -> list[str]:
    """Readable problems with the metadata (empty list = fine)."""
    errors: list[str] = []
    if meta.side_to_move not in ("w", "b"):
        errors.append("Side to move must be 'w' or 'b'.")
    if normalize_castling(meta.castling) != (meta.castling or "-"):
        errors.append("Castling must use K, Q, k, q in that order, or '-'.")
    if not is_valid_en_passant(meta.en_passant, meta.side_to_move):
        errors.append("En passant square must be '-', rank 6 when White moves, "
                      "or rank 3 when Black moves.")
    if meta.halfmove < 0:
        errors.append("Halfmove clock cannot be negative.")
    if meta.fullmove < 1:
        errors.append("Fullmove number starts at 1.")
    return errors


def meta_with_suggested_castling(board: Board, meta: PositionMeta) -> PositionMeta:
    """Return a COPY of meta with castling replaced by the suggestion."""
    return replace(meta, castling=suggest_castling(board))
