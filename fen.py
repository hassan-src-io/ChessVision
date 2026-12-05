"""
chessvision/position/fen.py
===========================
Our OWN FEN encoder and decoder (no library is used here).

What is FEN?
------------
Forsyth-Edwards Notation describes a chess position in one line of text,
made of 6 fields separated by spaces:

    rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1
    |_____________ placement ______________| |  |    |  | |
                                  side to move  |    |  | fullmove number
                                   castling rights   |  halfmove clock
                                         en passant square

* Placement lists rank 8 first and rank 1 last, files a -> h, ranks
  separated by '/'. This matches our board: row 0 = rank 8, col 0 = file a.
* Upper case = White (P N B R Q K), lower case = Black (p n b r q k).
* A DIGIT means "this many empty squares in a row".

DSA CONCEPT: RUN-LENGTH ENCODING (RLE)
--------------------------------------
RLE compresses a sequence by replacing a run of identical items with a
count. FEN uses it for empty squares only:
    [None, None, None, None, 'wP', None, None, None]  ->  "4P3"
Encoding walks each row once, keeping a counter of the current run:
    O(64) = O(1) for a chessboard, O(n) for a sequence of n cells.
Decoding is the reverse: a digit d expands to d empty cells.

DSA CONCEPT: HASH TABLE
-----------------------
PIECE_TO_FEN and FEN_TO_PIECE are dictionaries: O(1) translation in both
directions ('wP' <-> 'P', 'bN' <-> 'n').
"""
from __future__ import annotations

from chessvision.contracts import PIECES, Board, PositionMeta
from chessvision.position.board import empty_board

# 'wP' -> 'P', 'bP' -> 'p', ...   (white = upper case, black = lower case)
PIECE_TO_FEN: dict[str, str] = {
    p: (p[1].upper() if p[0] == "w" else p[1].lower()) for p in PIECES
}
# 'P' -> 'wP', 'p' -> 'bP', ...  (the reverse dictionary)
FEN_TO_PIECE: dict[str, str] = {v: k for k, v in PIECE_TO_FEN.items()}

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class FenError(ValueError):
    """Raised when a FEN string is not well-formed."""


# ==========================================================================
# ENCODER:  Board (+ PositionMeta)  ->  FEN
# ==========================================================================

def encode_rank(row: list[str | None]) -> str:
    """Encode ONE row of 8 cells with run-length encoding of empty squares."""
    out: list[str] = []
    empty_run = 0                       # length of the current run of empty squares
    for cell in row:
        if cell is None:
            empty_run += 1              # extend the run
        else:
            if empty_run:               # a run just ended: write its length
                out.append(str(empty_run))
                empty_run = 0
            out.append(PIECE_TO_FEN[cell])
    if empty_run:                       # the row ended inside a run
        out.append(str(empty_run))
    return "".join(out)


def board_to_placement(board: Board) -> str:
    """The first FEN field only: 8 encoded ranks joined by '/'."""
    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise FenError("Board must be 8x8")
    return "/".join(encode_rank(row) for row in board)


def board_to_fen(board: Board, meta: PositionMeta | None = None) -> str:
    """CONTRACT FUNCTION: full 6-field FEN from a Board and its metadata."""
    meta = meta or PositionMeta()
    return " ".join([
        board_to_placement(board),
        meta.side_to_move,
        meta.castling or "-",
        meta.en_passant or "-",
        str(meta.halfmove),
        str(meta.fullmove),
    ])


# ==========================================================================
# DECODER:  FEN  ->  Board (+ PositionMeta)
# ==========================================================================

def decode_rank(text: str, rank_number: int) -> list[str | None]:
    """Decode ONE rank such as '4P3' back into 8 cells."""
    row: list[str | None] = []
    for ch in text:
        if ch.isdigit():
            n = int(ch)
            if not 1 <= n <= 8:
                raise FenError(f"Rank {rank_number}: digit must be 1-8, got {ch!r}")
            row.extend([None] * n)       # expand the run
        elif ch in FEN_TO_PIECE:
            row.append(FEN_TO_PIECE[ch])
        else:
            raise FenError(f"Rank {rank_number}: unknown character {ch!r}")
    if len(row) != 8:
        raise FenError(f"Rank {rank_number} has {len(row)} squares, expected 8")
    return row


def placement_to_board(placement: str) -> Board:
    """Decode the first FEN field into an 8x8 Board."""
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise FenError(f"Placement needs 8 ranks separated by '/', found {len(ranks)}")
    board = empty_board()
    for r, text in enumerate(ranks):
        board[r] = decode_rank(text, rank_number=8 - r)
    return board


def parse_fen(fen: str) -> tuple[Board, PositionMeta]:
    """Decode a full FEN into (Board, PositionMeta).

    Missing trailing fields are filled with defaults, so a placement-only
    string like 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR' is accepted.
    This only checks the FORMAT. Chess legality is checked in validate.py.
    """
    if not isinstance(fen, str) or not fen.strip():
        raise FenError("FEN is empty")
    fields = fen.split()
    if len(fields) > 6:
        raise FenError(f"FEN has {len(fields)} fields, expected at most 6")
    defaults = ["", "w", "-", "-", "0", "1"]
    fields += defaults[len(fields):]               # pad missing fields
    placement, side, castling, ep, half, full = fields

    board = placement_to_board(placement)

    if side not in ("w", "b"):
        raise FenError(f"Side to move must be 'w' or 'b', got {side!r}")
    if castling != "-" and (any(ch not in "KQkq" for ch in castling)
                            or len(set(castling)) != len(castling)):
        raise FenError(f"Bad castling field {castling!r}")
    if ep != "-" and not (len(ep) == 2 and ep[0] in "abcdefgh" and ep[1] in "36"):
        raise FenError(f"Bad en passant field {ep!r}")
    try:
        halfmove, fullmove = int(half), int(full)
    except ValueError:
        raise FenError("Move clocks must be whole numbers") from None
    if halfmove < 0 or fullmove < 1:
        raise FenError("Halfmove must be >= 0 and fullmove >= 1")

    return board, PositionMeta(side, castling, ep, halfmove, fullmove)


def fen_to_board(fen: str) -> Board:
    """CONTRACT FUNCTION: FEN -> Board (metadata is ignored)."""
    return parse_fen(fen)[0]
