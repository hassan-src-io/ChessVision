"""Simple material + position heuristic used by the educational searches."""

from __future__ import annotations

import chess

from .constants import PIECE_VALUES

_VALUES = {chess.PAWN: PIECE_VALUES["P"], chess.KNIGHT: PIECE_VALUES["N"],
           chess.BISHOP: PIECE_VALUES["B"], chess.ROOK: PIECE_VALUES["R"],
           chess.QUEEN: PIECE_VALUES["Q"], chess.KING: 0}

MATE_SCORE = 100_000

# Small bonus for occupying the centre (d4,e4,d5,e5) and its ring.
_CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}
_RING = {chess.C3, chess.D3, chess.E3, chess.F3, chess.C4, chess.F4, chess.C5, chess.F5,
         chess.C6, chess.D6, chess.E6, chess.F6}


def piece_value(piece_type: int) -> int:
    return _VALUES[piece_type]


def material(board: chess.Board, color: bool) -> int:
    total = 0
    for pt, v in _VALUES.items():
        total += v * len(board.pieces(pt, color))
    return total


def material_balance(board: chess.Board, color: bool) -> int:
    """Material of ``color`` minus material of the opponent (centipawns)."""
    return material(board, color) - material(board, not color)


def evaluate(board: chess.Board, color: bool) -> int:
    """Static evaluation from ``color``'s point of view.

    Terminal positions: checkmate = +/-MATE_SCORE, stalemate/draw = 0.
    Otherwise material balance + 10 cp per central piece + 4 cp per ring piece
    + 2 cp per legal-move mobility difference (side to move only, cheap).
    """
    if board.is_checkmate():
        return -MATE_SCORE if board.turn == color else MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    score = material_balance(board, color)
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        bonus = 10 if sq in _CENTER else 4 if sq in _RING else 0
        score += bonus if piece.color == color else -bonus
    mobility = board.legal_moves.count()
    score += 2 * mobility if board.turn == color else -2 * mobility
    return score


def mvv_lva(board: chess.Board, move: chess.Move) -> int:
    """Most-Valuable-Victim / Least-Valuable-Attacker move-ordering score."""
    score = 0
    if board.is_capture(move):
        if board.is_en_passant(move):
            victim = chess.PAWN
        else:
            victim = board.piece_type_at(move.to_square)
        attacker = board.piece_type_at(move.from_square)
        score += 10 * _VALUES.get(victim, 0) - _VALUES.get(attacker, 0) + 10_000
    if move.promotion:
        score += _VALUES[move.promotion] + 5_000
    if board.gives_check(move):
        score += 500
    return score
