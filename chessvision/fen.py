"""Board matrix <-> FEN conversion (custom implementation).

The board matrix is an 8x8 list of lists. ``board[0]`` is rank 8 and
``board[7]`` is rank 1; ``board[r][0]`` is the a-file. Each cell holds a FEN
piece symbol (``"K"``, ``"p"``...) or ``None`` for an empty square.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .constants import CLASS_SYMBOLS, FILES

BoardMatrix = List[List[Optional[str]]]
_VALID = set(CLASS_SYMBOLS)


def empty_board() -> BoardMatrix:
    return [[None] * 8 for _ in range(8)]


def board_to_placement(board: BoardMatrix) -> str:
    """Encode an 8x8 matrix as the piece-placement field of a FEN string.

    Runs in O(64): each square is visited exactly once; consecutive empty
    squares in a rank are run-length encoded as a digit.
    """
    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise ValueError("board must be 8x8")
    ranks = []
    for row in board:
        out, empties = [], 0
        for cell in row:
            if cell is None or cell == "" or cell == ".":
                empties += 1
                continue
            if cell not in _VALID:
                raise ValueError(f"invalid piece symbol {cell!r}")
            if empties:
                out.append(str(empties))
                empties = 0
            out.append(cell)
        if empties:
            out.append(str(empties))
        ranks.append("".join(out))
    return "/".join(ranks)


def placement_to_board(placement: str) -> BoardMatrix:
    """Decode a FEN piece-placement field into an 8x8 matrix."""
    placement = placement.strip().split()[0]
    rows = placement.split("/")
    if len(rows) != 8:
        raise ValueError(f"expected 8 ranks, got {len(rows)}")
    board = empty_board()
    for r, row in enumerate(rows):
        f = 0
        for ch in row:
            if ch.isdigit():
                n = int(ch)
                if n < 1 or n > 8:
                    raise ValueError(f"bad empty-run {ch!r} in rank {8 - r}")
                f += n
            elif ch in _VALID:
                if f >= 8:
                    raise ValueError(f"rank {8 - r} overflows")
                board[r][f] = ch
                f += 1
            else:
                raise ValueError(f"invalid character {ch!r}")
            if f > 8:
                raise ValueError(f"rank {8 - r} overflows")
        if f != 8:
            raise ValueError(f"rank {8 - r} has {f} squares, expected 8")
    return board


@dataclass
class PositionMeta:
    """Metadata that cannot be inferred from a single image."""

    side_to_move: str = "w"          # "w" or "b"
    castling: str = "KQkq"           # subset of "KQkq" or "-"
    en_passant: str = "-"            # e.g. "e3" or "-"
    halfmove_clock: int = 0
    fullmove_number: int = 1

    def to_fields(self) -> str:
        castling = "".join(c for c in "KQkq" if c in self.castling) or "-"
        return f"{self.side_to_move} {castling} {self.en_passant or '-'} " \
               f"{self.halfmove_clock} {self.fullmove_number}"


def board_to_fen(board: BoardMatrix, meta: Optional[PositionMeta] = None) -> str:
    meta = meta or PositionMeta()
    return f"{board_to_placement(board)} {meta.to_fields()}"


def plausible_castling(board: BoardMatrix) -> str:
    """Castling rights consistent with king/rook placement (a best guess)."""
    rights = ""
    if board[7][4] == "K":
        if board[7][7] == "R":
            rights += "K"
        if board[7][0] == "R":
            rights += "Q"
    if board[0][4] == "k":
        if board[0][7] == "r":
            rights += "k"
        if board[0][0] == "r":
            rights += "q"
    return rights or "-"


def square_name(row: int, col: int) -> str:
    """Matrix coordinates -> algebraic name (row 0 = rank 8)."""
    return f"{FILES[col]}{8 - row}"


def square_to_rc(name: str) -> tuple:
    col = FILES.index(name[0])
    row = 8 - int(name[1])
    return row, col


def board_to_ascii(board: BoardMatrix) -> str:
    lines = []
    for r, row in enumerate(board):
        lines.append(f"{8 - r} " + " ".join(c or "." for c in row))
    lines.append("  " + " ".join(FILES))
    return "\n".join(lines)
