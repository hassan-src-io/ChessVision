"""
chessvision/position/board.py
=============================
The 8x8 board matrix and small helpers around it.

DSA CONCEPT: 2D ARRAY
---------------------
The board is a list of 8 rows, each row a list of 8 cells:

          col: 0    1    2    3    4    5    6    7
               a    b    c    d    e    f    g    h
    row 0  8  [bR,  bN,  bB,  bQ,  bK,  bB,  bN,  bR]
    row 1  7  [bP,  bP,  ...                       ]
    ...
    row 7  1  [wR,  wN,  wB,  wQ,  wK,  wB,  wN,  wR]

* Access one cell:  board[row][col]            -> O(1)
* Row 0 is rank 8 and col 0 is file a (the board as seen by White),
  which is exactly the order in which FEN lists the squares.

Square names <-> (row, col)
---------------------------
    file letter -> col :  col  = ord(file) - ord('a')      ('e' -> 4)
    rank digit  -> row :  row  = 8 - rank                   ( 4  -> 4)
So 'e4' -> (4, 4), 'a8' -> (0, 0), 'h1' -> (7, 7).
"""
from __future__ import annotations

from chessvision.contracts import PIECES, Board

FILES = "abcdefgh"   # col 0..7
RANKS = "87654321"   # row 0..7  (row 0 is rank 8)


def empty_board() -> Board:
    """Return a new 8x8 board with every cell = None.

    NOTE: we build each row separately with a list comprehension.
    `[[None] * 8] * 8` would be a BUG: it creates 8 references to the SAME
    row, so changing one row changes all of them.
    """
    return [[None for _ in range(8)] for _ in range(8)]


def copy_board(board: Board) -> Board:
    """Return an independent copy (changing the copy does not touch the original)."""
    return [row[:] for row in board]


def square_to_rc(square: str) -> tuple[int, int]:
    """'e4' -> (4, 4). Raises ValueError for anything that is not a real square."""
    if not isinstance(square, str) or len(square) != 2:
        raise ValueError(f"Bad square name: {square!r}")
    file_ch, rank_ch = square[0].lower(), square[1]
    if file_ch not in FILES or rank_ch not in "12345678":
        raise ValueError(f"Bad square name: {square!r}")
    col = ord(file_ch) - ord("a")
    row = 8 - int(rank_ch)
    return row, col


def rc_to_square(row: int, col: int) -> str:
    """(4, 4) -> 'e4'. The inverse of square_to_rc."""
    if not (0 <= row < 8 and 0 <= col < 8):
        raise ValueError(f"Row/col out of range: ({row}, {col})")
    return f"{FILES[col]}{8 - row}"


def get_piece(board: Board, square: str) -> str | None:
    """Read the piece on a square, e.g. get_piece(b, 'e1') -> 'wK'."""
    r, c = square_to_rc(square)
    return board[r][c]


def set_piece(board: Board, square: str, piece: str | None) -> None:
    """Put a piece (or None to clear) on a square. Changes the board in place."""
    if piece is not None and piece not in PIECES:
        raise ValueError(f"Unknown piece code: {piece!r}")
    r, c = square_to_rc(square)
    board[r][c] = piece


def iter_squares():
    """Yield (row, col, square_name) for all 64 squares, a8 first, h1 last."""
    for r in range(8):
        for c in range(8):
            yield r, c, rc_to_square(r, c)


def piece_counts(board: Board) -> dict[str, int]:
    """Count each piece type, e.g. {'wP': 8, 'bK': 1, ...}.

    DSA: a dictionary (hash table) used as a counter, O(64) = O(1) work.
    """
    counts: dict[str, int] = {p: 0 for p in PIECES}
    for row in board:
        for cell in row:
            if cell is not None:
                counts[cell] += 1
    return counts


def board_to_ascii(board: Board) -> str:
    """Pretty text view for debugging and tests ('.' = empty square)."""
    lines = []
    for r in range(8):
        cells = [(board[r][c] or "..") for c in range(8)]
        lines.append(f"{8 - r} " + " ".join(cells))
    lines.append("  " + " ".join(f" {f}" for f in FILES))
    return "\n".join(lines)
