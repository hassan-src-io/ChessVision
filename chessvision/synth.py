"""Synthetic training-data generator.

Renders random chess positions as top-down board images with YOLO labels,
and optionally embeds them in a camera-like "scene" (frame, background,
perspective tilt, lighting, noise) to test board localisation end to end.

Piece shapes come from the chess glyphs of the fonts installed with Windows
(Segoe UI Symbol, MS Gothic). This gives an unlimited, perfectly labelled
dataset for screens / printed diagrams. Physical 3-D pieces need real
labelled photos: ``scripts/train.py`` accepts any YOLO dataset for that.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .constants import CLASS_SYMBOLS, OUTLINE_GLYPH, SYMBOL_TO_CLASS, SYMBOL_TO_GLYPH
from .fen import BoardMatrix, board_to_placement, empty_board, placement_to_board, square_name
from .square_mapping import matrix_to_cell

FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/seguisym.ttf",
    "C:/Windows/Fonts/msgothic.ttc",
    # Linux (e.g. Colab): apt-get install fonts-dejavu-core fonts-freefont-ttf
    #                     fonts-noto-core fonts-symbola
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/truetype/ancient-scripts/Symbola_hint.ttf",
    "/usr/share/fonts/truetype/symbola/Symbola.ttf",
    # macOS
    "/System/Library/Fonts/Apple Symbols.ttf",
]

# (light, dark) square colours in RGB.
PALETTES = [
    ((240, 217, 181), (181, 136, 99)),   # classic brown
    ((238, 238, 210), (118, 150, 86)),   # green
    ((222, 227, 230), (140, 162, 173)),  # blue-grey
    ((255, 255, 255), (170, 170, 170)),  # print grey
    ((232, 235, 239), (125, 135, 150)),  # slate
    ((255, 206, 158), (209, 139, 71)),   # orange wood
    ((240, 240, 240), (90, 90, 90)),     # high contrast
    ((214, 199, 170), (120, 90, 60)),    # dark wood
]


def has_chess_glyphs(path: str) -> bool:
    """True if the font really draws distinct chess glyphs (not the missing-glyph box)."""
    try:
        font = ImageFont.truetype(path, 40)
        masks = [bytes(font.getmask(ch)) for ch in ("♚", "♛", "♟", "￿")]
    except OSError:
        return False
    return bool(masks[0]) and len({masks[0], masks[1], masks[2]}) == 3 and masks[0] != masks[3]


def available_fonts() -> List[str]:
    return [f for f in FONT_CANDIDATES if os.path.exists(f) and has_chess_glyphs(f)]


@dataclass
class Label:
    class_id: int
    box: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    square: str = ""


@dataclass
class RenderedBoard:
    image: np.ndarray                    # BGR
    labels: List[Label]
    fen: str                             # placement field
    orientation: int


@dataclass
class Scene:
    image: np.ndarray                    # BGR
    corners: np.ndarray                  # 4x2 TL,TR,BR,BL of the playing area
    board: RenderedBoard = field(repr=False, default=None)


# ----------------------------------------------------------------- positions
def random_position(rng: random.Random) -> str:
    """Random placement field: either a random game or a random piece scatter."""
    mode = rng.random()
    if mode < 0.55:
        board = chess.Board()
        for _ in range(rng.randint(0, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            # Prefer captures sometimes so material thins out realistically.
            caps = [m for m in moves if board.is_capture(m)]
            board.push(rng.choice(caps if caps and rng.random() < 0.4 else moves))
        return board.board_fen()
    # Scatter: kings plus a random multiset of pieces.
    matrix = empty_board()
    squares = [(r, c) for r in range(8) for c in range(8)]
    rng.shuffle(squares)
    n = rng.randint(2, 32)
    pieces = ["K", "k"] + [rng.choice(CLASS_SYMBOLS) for _ in range(n - 2)]
    for (r, c), p in zip(squares, pieces):
        if p in "Pp" and r in (0, 7):
            p = rng.choice("NBRQ") if p == "P" else rng.choice("nbrq")
        matrix[r][c] = p
    return board_to_placement(matrix)


# ----------------------------------------------------------------- rendering
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def render_board(placement: str, size: int = 640, orientation: int = 0,
                 rng: Optional[random.Random] = None, fonts: Optional[Sequence[str]] = None,
                 coords: Optional[bool] = None) -> RenderedBoard:
    rng = rng or random.Random()
    fonts = list(fonts or available_fonts())
    if not fonts:
        raise RuntimeError("No font with chess glyphs found; see FONT_CANDIDATES")
    matrix: BoardMatrix = placement_to_board(placement)

    light, dark = rng.choice(PALETTES)
    jitter = lambda c: tuple(int(np.clip(v + rng.randint(-18, 18), 0, 255)) for v in c)
    light, dark = jitter(light), jitter(dark)

    img = Image.new("RGB", (size, size), light)
    draw = ImageDraw.Draw(img)
    cell = size / 8.0
    for r in range(8):
        for c in range(8):
            row, col = _cell_to_matrix(r, c, orientation)
            if (row + col) % 2 == 1:  # a8 (row 0, col 0) is a light square
                draw.rectangle([c * cell, r * cell, (c + 1) * cell - 1, (r + 1) * cell - 1], fill=dark)
    if rng.random() < 0.3:
        line = tuple(int(v * 0.6) for v in dark)
        for i in range(9):
            draw.line([(i * cell, 0), (i * cell, size)], fill=line, width=1)
            draw.line([(0, i * cell), (size, i * cell)], fill=line, width=1)

    # Coordinates drawn inside edge squares, as many online boards do.
    if coords is None:
        coords = rng.random() < 0.35
    if coords:
        cf = _font(fonts[0], max(8, int(cell * 0.18)))
        for i in range(8):
            mr, mc = 7, i
            row, col = _cell_to_matrix(mr, mc, orientation)
            draw.text((mc * cell + 3, (mr + 1) * cell - 3), "abcdefgh"[col],
                      fill=dark if (row + col) % 2 == 0 else light, font=cf, anchor="lb")
            mr, mc = i, 7
            row, col = _cell_to_matrix(mr, mc, orientation)
            draw.text(((mc + 1) * cell - 3, mr * cell + 3), str(8 - row),
                      fill=dark if (row + col) % 2 == 0 else light, font=cf, anchor="rt")

    font_path = rng.choice(fonts)
    piece_scale = rng.uniform(0.72, 0.95)
    white_style = rng.choice(["filled", "filled", "outline"])
    white_fill = tuple([rng.randint(225, 255)] * 3)
    ink = tuple([rng.randint(0, 50)] * 3)
    black_fill = tuple([rng.randint(0, 60)] * 3)
    stroke = rng.choice([1, 2, 2, 3])
    black_stroke_fill = rng.choice([ink, (200, 200, 200)])

    labels: List[Label] = []
    for row in range(8):
        for col in range(8):
            sym = matrix[row][col]
            if sym is None:
                continue
            ir, ic = matrix_to_cell(row, col, orientation)
            fsize = int(cell * piece_scale * rng.uniform(0.95, 1.05))
            font = _font(font_path, fsize)
            cx = (ic + 0.5) * cell + rng.uniform(-0.06, 0.06) * cell
            cy = (ir + 0.5) * cell + rng.uniform(-0.06, 0.06) * cell
            upper = sym.upper()
            if sym.isupper():
                if white_style == "outline":
                    glyph, kw = OUTLINE_GLYPH[upper], dict(fill=ink + (255,))
                else:
                    glyph, kw = SYMBOL_TO_GLYPH[upper], dict(fill=white_fill + (255,), stroke_width=stroke,
                                                             stroke_fill=ink + (255,))
            else:
                glyph, kw = SYMBOL_TO_GLYPH[upper], dict(fill=black_fill + (255,),
                                                         stroke_width=rng.choice([0, 1]),
                                                         stroke_fill=black_stroke_fill + (255,))
            # Draw on a local RGBA patch so the label is the *ink* bounding box.
            P = int(cell * 2)
            patch = Image.new("RGBA", (P, P), (0, 0, 0, 0))
            ImageDraw.Draw(patch).text((P / 2, P / 2), glyph, font=font, anchor="mm", **kw)
            ink_box = patch.getchannel("A").point(lambda a: 255 if a > 40 else 0).getbbox()
            if ink_box is None:
                continue
            ox, oy = int(round(cx - P / 2)), int(round(cy - P / 2))
            img.paste(patch, (ox, oy), patch)
            x1, y1 = max(0.0, ox + ink_box[0]), max(0.0, oy + ink_box[1])
            x2, y2 = min(size - 1.0, ox + ink_box[2]), min(size - 1.0, oy + ink_box[3])
            labels.append(Label(SYMBOL_TO_CLASS[sym], (x1, y1, x2, y2), square_name(row, col)))

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    return RenderedBoard(bgr, labels, placement, orientation)


def _cell_to_matrix(r: int, c: int, orientation: int):
    from .square_mapping import cell_to_matrix
    return cell_to_matrix(r, c, orientation)


# ------------------------------------------------------------- augmentation
def photometric(img: np.ndarray, rng: random.Random, strength: float = 1.0) -> np.ndarray:
    out = img.astype(np.float32)
    h, w = out.shape[:2]
    # Brightness / contrast.
    alpha = 1.0 + rng.uniform(-0.25, 0.2) * strength
    beta = rng.uniform(-30, 30) * strength
    out = out * alpha + beta
    # Colour cast.
    out *= np.array([rng.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32) ** strength
    # Lighting gradient (simulates a lamp to one side).
    if rng.random() < 0.6 * strength:
        gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
        xs, ys = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        grad = 1.0 + 0.25 * strength * (gx * xs + gy * ys) / 2
        out *= grad[..., None]
    # Soft shadow blob.
    if rng.random() < 0.3 * strength:
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(mask, (rng.randint(0, w), rng.randint(0, h)),
                    (rng.randint(w // 8, w // 3), rng.randint(h // 8, h // 3)),
                    rng.uniform(0, 180), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(w, h) / 25)
        out *= (1 - 0.35 * mask)[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5 * strength:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.6 * strength:
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 9), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.5 * strength:
        q = rng.randint(35, 90)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return out


def small_warp(rb: RenderedBoard, rng: random.Random, max_shift: float = 0.015) -> RenderedBoard:
    """Simulate imperfect corner detection: jitter the corners a little."""
    size = rb.image.shape[0]
    src = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    dst = src + np.array([[rng.uniform(-1, 1) * max_shift * size for _ in range(2)] for _ in range(4)],
                         np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(rb.image, H, (size, size), borderMode=cv2.BORDER_REPLICATE)
    labels = []
    for lb in rb.labels:
        x1, y1, x2, y2 = lb.box
        pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32).reshape(-1, 1, 2)
        t = cv2.perspectiveTransform(pts, H).reshape(4, 2)
        box = (float(np.clip(t[:, 0].min(), 0, size - 1)), float(np.clip(t[:, 1].min(), 0, size - 1)),
               float(np.clip(t[:, 0].max(), 0, size - 1)), float(np.clip(t[:, 1].max(), 0, size - 1)))
        labels.append(Label(lb.class_id, box, lb.square))
    return RenderedBoard(img, labels, rb.fen, rb.orientation)


# --------------------------------------------------------------------- scenes
def _background(w: int, h: int, rng: random.Random) -> np.ndarray:
    base = np.array([rng.randint(30, 230) for _ in range(3)], np.uint8)
    bg = np.ones((h, w, 3), np.uint8) * base
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    noise = cv2.GaussianBlur(nrng.normal(0, 25, (h, w)).astype(np.float32), (0, 0), rng.uniform(2, 12))
    bg = np.clip(bg.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    for _ in range(rng.randint(0, 6)):  # clutter
        color = tuple(int(v) for v in nrng.integers(0, 255, 3))
        p1 = (rng.randint(0, w), rng.randint(0, h))
        if rng.random() < 0.5:
            cv2.line(bg, p1, (rng.randint(0, w), rng.randint(0, h)), color, rng.randint(1, 6))
        else:
            cv2.circle(bg, p1, rng.randint(5, 60), color, -1)
    return bg


def render_scene(rb: RenderedBoard, rng: random.Random, canvas: Tuple[int, int] = (1280, 960),
                 tilt: float = 0.12) -> Scene:
    size = rb.image.shape[0]
    W, H = canvas
    # Optional wooden/plastic frame around the playing area.
    fw = int(size * rng.choice([0, 0, 0.04, 0.06, 0.09]))
    frame_color = tuple(int(v) for v in rng.choice([(40, 60, 90), (30, 30, 30), (70, 110, 150),
                                                     (200, 200, 200), (20, 50, 70)]))
    framed = cv2.copyMakeBorder(rb.image, fw, fw, fw, fw, cv2.BORDER_CONSTANT, value=frame_color)
    fs = framed.shape[0]

    src = np.array([[0, 0], [fs, 0], [fs, fs], [0, fs]], np.float32)
    for _attempt in range(50):  # the whole board must be inside the picture
        side = rng.uniform(0.55, 0.85) * min(W, H)
        cx = W / 2 + rng.uniform(-0.12, 0.12) * W
        cy = H / 2 + rng.uniform(-0.1, 0.1) * H
        rot = np.deg2rad(rng.uniform(-12, 12))
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32) * side / 2
        R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]], np.float32)
        dst = base @ R.T
        # Perspective: far edge (top) narrower, plus random jitter.
        persp = rng.uniform(0, tilt * 1.5)
        dst[0, 0] += persp * side / 2
        dst[1, 0] -= persp * side / 2
        dst += np.array([[rng.uniform(-tilt, tilt) * side / 2 for _ in range(2)] for _ in range(4)],
                        np.float32) * 0.5
        dst += np.array([cx, cy], np.float32)
        if (dst[:, 0].min() > 0.03 * W and dst[:, 0].max() < 0.97 * W and
                dst[:, 1].min() > 0.03 * H and dst[:, 1].max() < 0.97 * H):
            break
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))

    bg = _background(W, H, rng)
    warped = cv2.warpPerspective(framed, Hm, (W, H))
    mask = cv2.warpPerspective(np.ones((fs, fs), np.uint8) * 255, Hm, (W, H))
    out = np.where(mask[..., None] > 0, warped, bg)

    inner = np.array([[fw, fw], [fw + size, fw], [fw + size, fw + size], [fw, fw + size]],
                     np.float32).reshape(-1, 1, 2)
    corners = cv2.perspectiveTransform(inner, Hm).reshape(4, 2)
    out = photometric(out, rng)
    return Scene(out, corners, rb)


# ---------------------------------------------------------------- YOLO export
def to_yolo_lines(labels: Sequence[Label], size: int) -> List[str]:
    lines = []
    for lb in labels:
        x1, y1, x2, y2 = lb.box
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{lb.class_id} {(x1 + x2) / 2 / size:.6f} {(y1 + y2) / 2 / size:.6f} "
                     f"{(x2 - x1) / size:.6f} {(y2 - y1) / size:.6f}")
    return lines
