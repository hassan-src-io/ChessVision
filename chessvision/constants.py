"""Shared constants: the 12 piece classes and board geometry."""

# YOLO class index -> FEN symbol. Uppercase = white, lowercase = black.
CLASS_SYMBOLS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]

CLASS_NAMES = [
    "white_pawn", "white_knight", "white_bishop", "white_rook", "white_queen", "white_king",
    "black_pawn", "black_knight", "black_bishop", "black_rook", "black_queen", "black_king",
]

SYMBOL_TO_CLASS = {s: i for i, s in enumerate(CLASS_SYMBOLS)}
SYMBOL_TO_NAME = dict(zip(CLASS_SYMBOLS, CLASS_NAMES))

# Unicode glyphs (filled set) used by the synthetic renderer and UI.
SYMBOL_TO_GLYPH = {
    "K": "♚", "Q": "♛", "R": "♜", "B": "♝", "N": "♞", "P": "♟",
}
OUTLINE_GLYPH = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
}

FILES = "abcdefgh"
RANKS = "12345678"
BOARD_SIZE = 8
EMPTY = None

# Conventional piece values (centipawns) used by the educational heuristic.
PIECE_VALUES = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}
