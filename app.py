"""ChessVision - Streamlit dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import time

import chess
import chess.svg
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from chessvision.board_detection import find_board_corners
from chessvision.camera import grab_ip_webcam_photo, ip_webcam_video_url, open_camera, read_frame
from chessvision.constants import CLASS_SYMBOLS, SYMBOL_TO_NAME
from chessvision.detector import load_detector
from chessvision.engine import find_stockfish, recommend_move
from chessvision.fen import (PositionMeta, board_to_fen, board_to_placement, placement_to_board,
                             plausible_castling, square_to_rc)
from chessvision.pipeline import analyze, annotate, draw_corners, draw_detections
from chessvision.search import compare
from chessvision.validation import game_state, validate_fen

st.set_page_config(page_title="ChessVision", page_icon="♞", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_detector():
    """The YOLO model for real 3-D pieces, or None if its file is missing."""
    return load_detector()


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def board_svg(fen: str, arrow_uci: str | None = None, flipped: bool = False, size: int = 420) -> str:
    try:
        board = chess.Board(fen)
    except ValueError:
        board = chess.Board(None)
        board.set_board_fen(fen.split()[0])
    arrows = []
    if arrow_uci:
        mv = chess.Move.from_uci(arrow_uci)
        arrows = [chess.svg.Arrow(mv.from_square, mv.to_square, color="#2e8b57cc")]
    return chess.svg.board(board, arrows=arrows, size=size, flipped=flipped)


def show_svg(svg: str) -> None:
    st.markdown(f'<div style="display:flex;justify-content:center">{svg}</div>', unsafe_allow_html=True)


def assume_castling(placement: str) -> None:
    """Pre-fill castling rights from where the kings and rooks stand."""
    rights = plausible_castling(placement_to_board(placement))
    st.session_state.castling = [c for c in rights if c in "KQkq"]


def set_position(placement: str, source: str) -> None:
    st.session_state.placement = placement
    st.session_state.source = source
    st.session_state.move = None
    assume_castling(placement)
    st.session_state.update(en_passant="-", halfmove=0, fullmove=1)


def stop_preview() -> None:
    """The preview would replace the new photo, so "Take photo" switches it off first."""
    st.session_state.preview = False


def connect_phone() -> None:
    """When the address changes: if the phone answers, start the live preview."""
    st.session_state.phone_error = None
    st.session_state.preview = False
    if not st.session_state.phone_address.strip():
        return
    try:
        st.session_state.last_frame = grab_ip_webcam_photo(st.session_state.phone_address)
        st.session_state.preview = True
    except (RuntimeError, ValueError) as exc:
        st.session_state.phone_error = str(exc)


def use_saved_photo() -> None:
    """Analyse the chosen file as if the phone had just taken it."""
    saved = st.session_state.saved_photo
    if saved is None:
        return
    img = cv2.imdecode(np.frombuffer(saved.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    st.session_state.saved_photo_error = img is None
    if img is not None:
        st.session_state.last_frame = img


# ------------------------------------------------------------------ state
for key, default in {"placement": "8/8/8/8/8/8/8/8", "source": "", "result": None, "move": None,
                     "last_frame": None, "castling": [], "en_passant": "-", "halfmove": 0,
                     "fullmove": 1}.items():
    st.session_state.setdefault(key, default)
# Streamlit forgets the value of a widget that is not shown; re-assigning keeps the advanced options.
for key in ("castling", "en_passant", "halfmove", "fullmove"):
    st.session_state[key] = st.session_state[key]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("♞ ChessVision")
    st.caption("Chessboard recognition, FEN generation and move prediction")
    detector = get_detector()
    if detector is None:
        st.error("The piece model models/chessvision_yolo_photo.onnx is missing.")
    else:
        st.success(f"Detector: {detector.name}")
    sf = find_stockfish()
    if sf:
        st.success("Stockfish: found")
    else:
        st.warning("Stockfish not found - the built-in alpha-beta search will be used. "
                   "Set STOCKFISH_PATH or put the binary in ./engines/.")
    st.divider()
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
    orient_label = st.selectbox("Board orientation", ["auto", "white at bottom", "black at bottom"])
    orientation = {"auto": "auto", "white at bottom": 0, "black at bottom": 180}[orient_label]
    manual = st.checkbox("Set board corners manually")

# ------------------------------------------------------------------ input
st.header("1 · Capture")
st.caption("On the phone: open **IP Webcam**, tap *Start server*, and type the address it shows. "
           "The phone and this computer must be on the same Wi-Fi. Hold the phone at about 45 degrees, "
           "with the whole board in view.")
addr = st.text_input("Phone address", placeholder="192.168.1.5:8080", key="phone_address",
                     on_change=connect_phone)
video_src = None
if addr.strip():
    try:
        video_src = ip_webcam_video_url(addr)
    except ValueError:
        pass                    # connect_phone has already explained the problem
    if st.session_state.get("phone_error"):
        st.error(st.session_state.phone_error)
    if video_src and st.button("Take photo (full resolution)", type="primary", on_click=stop_preview):
        try:
            st.session_state.last_frame = grab_ip_webcam_photo(addr)
        except RuntimeError as exc:
            st.error(str(exc))
        else:
            if st.session_state.get("phone_error"):     # the phone answers now
                st.session_state.phone_error = None
                st.rerun()
run = st.toggle("Live preview (press Take photo when the board is in view)", key="preview",
                disabled=video_src is None)
with st.expander("Use a saved photo instead"):
    st.file_uploader("Photo of the board", type=["jpg", "jpeg", "png"], key="saved_photo",
                     on_change=use_saved_photo, disabled=run,
                     help="A backup for when the phone or the Wi-Fi is not available.")
    if st.session_state.get("saved_photo_error"):
        st.error("That file could not be read as a picture.")
placeholder = st.empty()
if run and video_src is not None:
    try:
        cap = open_camera(video_src)
    except RuntimeError as exc:
        st.error(f"{exc}. Check that IP Webcam is running at that address.")
    else:
        try:
            while run:
                frame = read_frame(cap)
                if frame is None:
                    st.error("Camera read failed.")
                    break
                st.session_state.last_frame = frame
                preview_corners = find_board_corners(frame, max_dim=480)
                shown = draw_corners(frame, preview_corners) if preview_corners is not None else frame
                placeholder.image(to_rgb(shown), channels="RGB", width="stretch")
                time.sleep(0.05)
        finally:
            cap.release()
image = st.session_state.last_frame
if image is not None and not run:
    placeholder.image(to_rgb(image), caption="Last captured frame", width="stretch")

corners = None
if manual and image is not None:
    h, w = image.shape[:2]
    st.caption("Corner pixel coordinates (top-left, top-right, bottom-right, bottom-left of the playing area)")
    cols = st.columns(4)
    defaults = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    pts = []
    for col, name, (dx, dy) in zip(cols, ["TL", "TR", "BR", "BL"], defaults):
        with col:
            x = st.number_input(f"{name} x", 0, w - 1, dx, key=f"cx{name}")
            y = st.number_input(f"{name} y", 0, h - 1, dy, key=f"cy{name}")
            pts.append((x, y))
    corners = np.array(pts, np.float32)

# ------------------------------------------------------------------ recognition
st.header("2 · Recognise")
if image is not None and detector is not None:
    img_key = (hash(image.tobytes()), conf, orientation,
               None if corners is None else corners.tobytes())
    clicked = st.button("Detect board and pieces", type="primary")
    if clicked or st.session_state.get("img_key") != img_key:
        st.session_state.img_key = img_key
        res = analyze(image, detector, corners=corners, orientation=orientation, conf=conf)
        st.session_state.result = res
        if res.ok:
            set_position(res.placement, "vision")
    res = st.session_state.result
    if res is not None:
        if not res.ok:
            st.error(res.message)
        else:
            c1, c2 = st.columns(2)
            with c1:
                outline = draw_corners(image, res.corners)
                if res.photo_detections:
                    outline = draw_detections(outline, res.photo_detections)
                st.image(to_rgb(outline), width="stretch",
                         caption="Board outline and pieces" if res.photo_detections else "Detected board outline")
            with c2:
                st.image(to_rgb(annotate(res.warped, res.detections, res.orientation)),
                         caption="Rectified board"
                         + (" · dots = projected piece bases" if res.photo_detections else ""), width="stretch")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pieces", len(res.table))
            m2.metric("Mean confidence",
                      f"{np.mean([d.confidence for d in res.table.values()]):.2f}" if res.table else "-")
            m3.metric("Board detection", f"{res.timings_ms.get('board_detection', 0):.0f} ms")
            m4.metric("Piece detection", f"{res.timings_ms.get('piece_detection', 0):.0f} ms")
            if orientation == "auto" and res.photo_detections:
                side_seen = {0: "at the bottom", 90: "on the right", 180: "at the top", 270: "on the left"}
                st.info(f"The app guessed that White's side is **{side_seen[res.orientation]}** of the photo. "
                        "If that is wrong, take the photo from White's or Black's side and set **Board orientation** "
                        "in the sidebar.")
            for sq, d in res.table.items():
                name = SYMBOL_TO_NAME[d.symbol].replace("_", " ")
                before = SYMBOL_TO_NAME[d.corrected_from].replace("_", " ") if d.corrected_from else ""
                if d.symbol in "Kk" and before:
                    st.warning(f"No {name} was found, so the likeliest piece became it: {sq} (read as {before}). "
                               "Please check it.")
                elif d.symbol in "Kk" and d.confidence < conf:
                    st.warning(f"The {name} was hard to see. The app thinks it is on {sq}. Please check it.")
                elif before:
                    st.warning(f"{sq} looked like a second {before}, so it was changed to the next best guess: "
                               f"{name}. Please check both squares.")
            with st.expander("Detections (sorted by confidence)"):
                rows = [{"square": sq, "piece": SYMBOL_TO_NAME[d.symbol], "symbol": d.symbol,
                         "confidence": round(d.confidence, 3)} for sq, d in res.table.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                if res.conflicts:
                    st.warning("Rejected lower-confidence duplicates: " +
                               ", ".join(f"{sq}:{d.symbol}({d.confidence:.2f})" for sq, d in res.conflicts))
else:
    st.info("Take a photo with the phone, or use a saved one, to start.")

# ------------------------------------------------------------------ correction
st.header("3 · Correct & complete the position")
left, right = st.columns([1, 1])
with left:
    board_matrix = placement_to_board(st.session_state.placement)
    st.caption("Fix a square")
    e1, e2, e3 = st.columns([1, 2, 1])
    squares = [f + r for r in "87654321" for f in "abcdefgh"]
    with e1:
        sq = st.selectbox("Square", squares, index=squares.index("e4"))
    with e2:
        options = ["(empty)"] + [f"{s} – {SYMBOL_TO_NAME[s]}" for s in CLASS_SYMBOLS]
        r, c = square_to_rc(sq)
        current = board_matrix[r][c]
        piece = st.selectbox("Piece", options, index=0 if current is None else 1 + CLASS_SYMBOLS.index(current))
    with e3:
        st.write("")
        if st.button("Apply"):
            board_matrix[r][c] = None if piece == "(empty)" else piece.split(" ")[0]
            st.session_state.placement = board_to_placement(board_matrix)
            if not st.session_state.get("advanced"):
                assume_castling(st.session_state.placement)
            st.rerun()

    side = st.radio("Side to move", ["White", "Black"], horizontal=True)
    if st.toggle("Advanced options", key="advanced",
                 help="Details a photo cannot show. While this is off, castling rights are assumed from "
                      "where the kings and rooks stand."):
        placement = st.text_input("Piece placement (FEN field 1)", st.session_state.placement)
        try:
            new_placement = board_to_placement(placement_to_board(placement))
        except ValueError as exc:
            st.error(f"Invalid placement: {exc}")
        else:
            if new_placement != st.session_state.placement:
                st.session_state.placement = new_placement
                st.rerun()
        m1, m2 = st.columns(2)
        with m1:
            st.multiselect("Castling rights", ["K", "Q", "k", "q"], key="castling")
            st.text_input("En-passant target square", key="en_passant")
        with m2:
            st.number_input("Half-move clock", 0, 200, key="halfmove")
            st.number_input("Full-move number", 1, 500, key="fullmove")
    rights = "".join(c for c in "KQkq" if c in st.session_state.castling)
    meta = PositionMeta("w" if side == "White" else "b", rights or "-",
                        st.session_state.en_passant.strip() or "-",
                        st.session_state.halfmove, st.session_state.fullmove)
    fen = board_to_fen(board_matrix, meta)
    st.markdown("**FEN Notation:**")
    st.code(fen, language=None)
    ok, problems = validate_fen(fen)
    if ok:
        st.success("Valid position · " + game_state(fen))
    else:
        for p in problems:
            st.error(p)

with right:
    flip = st.toggle("View from Black's side")
    if st.session_state.move is not None and st.session_state.get("move_fen") != fen:
        st.session_state.move = None  # position changed since the engine ran
    show_svg(board_svg(fen, st.session_state.move.uci if st.session_state.move else None, flipped=flip))

# ------------------------------------------------------------------ analysis
st.header("4 · AI analysis")
tab_engine, tab_search = st.tabs(["Best move", "Search algorithms (BFS / DFS / Greedy)"])
with tab_engine:
    c1, c2, c3 = st.columns(3)
    think = c1.slider("Stockfish think time (s)", 0.1, 5.0, 2.0, 0.1)
    ab_depth = c2.slider("Built-in search depth (fallback)", 1, 4, 3)
    use_sf = c3.toggle("Use Stockfish when available", value=True)
    if st.button("Recommend a move", type="primary", disabled=not ok):
        with st.spinner("Thinking..."):
            st.session_state.move = recommend_move(fen, think_time=think, fallback_depth=ab_depth,
                                                   prefer_stockfish=use_sf)
            st.session_state.move_fen = fen
        st.rerun()
    mv = st.session_state.move
    if mv is not None:
        if mv.san is None:
            st.info("No legal moves - the game is over.")
        else:
            st.subheader(f"Recommended: {mv.san}")
            st.write(f"Engine: **{mv.source}** · evaluation **{mv.score}** · depth {mv.depth} · "
                     f"nodes {mv.nodes:,}")
            st.write("Principal variation: " + " ".join(mv.pv[:12]))
            if mv.note:
                st.caption(mv.note)
            st.caption("This is the best move found under the selected engine settings, not a guaranteed "
                       "absolute optimum.")

with tab_search:
    st.write("Educational depth-limited searches over the position graph (states = positions, "
             "edges = legal moves). Both sides' moves are explored, so a path shows the goal is "
             "*reachable*, not forced.")
    c1, c2, c3, c4 = st.columns(4)
    goal = c1.selectbox("Goal", ["mate", "material"],
                        format_func=lambda g: "Checkmate by side to move" if g == "mate" else "Win material")
    thr = c2.number_input("Material gain (cp)", 100, 900, 300, 100, disabled=goal != "material")
    depth = c3.slider("Depth limit (plies)", 1, 4, 3)
    max_nodes = c4.number_input("Max expanded states", 1_000, 200_000, 30_000, 1_000)
    algos = st.multiselect("Algorithms", ["BFS", "DFS", "DFS (recursive)", "Greedy best-first"],
                           default=["BFS", "DFS", "DFS (recursive)", "Greedy best-first"])
    if st.button("Run searches", disabled=not ok):
        with st.spinner("Searching..."):
            results = compare(fen, goal, int(thr), depth, int(max_nodes), algos)
        df = pd.DataFrame([r.as_row() for r in results])
        st.dataframe(df, hide_index=True, width="stretch")
        st.bar_chart(df.set_index("algorithm")[["visited", "generated", "max_frontier"]], stack=False)
        st.caption("BFS: O(b^d) time and memory, shortest path. DFS: O(b^d) time, O(b·d) memory, any path. "
                   "Greedy: heap-ordered by heuristic, O(log n) per push/pop; fast when the heuristic is "
                   "informative, but not optimal.")
