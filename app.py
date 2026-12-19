"""ChessVision - Streamlit dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import random
import time

import chess
import chess.svg
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from chessvision.camera import grab_ip_webcam_photo, ip_webcam_video_url, open_camera, read_frame
from chessvision.constants import CLASS_SYMBOLS, SYMBOL_TO_NAME
from chessvision.detector import DETECTOR_KINDS, available_detectors, load_detector, torch_available
from chessvision.engine import find_stockfish, recommend_move
from chessvision.fen import (PositionMeta, board_to_fen, board_to_placement, placement_to_board,
                             plausible_castling, square_to_rc)
from chessvision.pipeline import analyze, annotate, draw_corners, draw_detections
from chessvision.search import compare
from chessvision.synth import random_position, render_board, render_scene
from chessvision.validation import game_state, validate_fen

ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="ChessVision", page_icon="♞", layout="wide")

try:  # optional: live WebRTC video (needs PyAV, which some systems block)
    from streamlit_webrtc import webrtc_streamer  # type: ignore
    HAVE_WEBRTC = True
except Exception:
    HAVE_WEBRTC = False


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_detector(kind: str | None = None):
    return load_detector(kind)


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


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


def set_position(placement: str, source: str) -> None:
    st.session_state.placement = placement
    st.session_state.source = source
    st.session_state.move = None
    board = placement_to_board(placement)
    st.session_state.castling = plausible_castling(board)


# ------------------------------------------------------------------ state
for key, default in {"placement": "8/8/8/8/8/8/8/8", "source": "", "result": None, "image": None,
                     "move": None, "castling": "-", "last_frame": None}.items():
    st.session_state.setdefault(key, default)

kinds = available_detectors()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("♞ ChessVision")
    st.caption("Chessboard recognition, FEN generation and move prediction")
    source = st.radio("Input", ["Sample scene", "Upload image", "Camera snapshot", "Live camera (webcam or phone)"]
                      + (["Live webcam (WebRTC)"] if HAVE_WEBRTC else []))
    # Sample scenes are flat drawings; photos and cameras normally show real pieces.
    real_photo = source != "Sample scene"
    kind = (st.selectbox("Piece detector", kinds, format_func=DETECTOR_KINDS.get,
                         index=kinds.index("photo") if real_photo and "photo" in kinds else 0,
                         key="detector_photo" if real_photo else "detector_sample",
                         help="Real boards need the 3-D pieces detector. For a screenshot or a printed diagram, "
                              "choose the square classifier.")
            if len(kinds) > 1 else None)
    detector = get_detector(kind)
    if detector is None:
        st.error("No trained model found in ./models. Run `python scripts/train_square_classifier.py` "
                 "(or train YOLO) first.")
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
    orient_label = st.selectbox("Board orientation", ["auto", "white at bottom (0°)", "white on right (90°)",
                                                      "black at bottom (180°)", "white on left (270°)"])
    orientation = "auto" if orient_label == "auto" else int(orient_label.split("(")[1].rstrip("°)"))
    rectified = st.checkbox("Image is already a cropped, top-down board", value=False,
                            help="Skip board localisation (e.g. a screenshot of an online board).")
    manual = st.checkbox("Set board corners manually")

# ------------------------------------------------------------------ input
st.header("1 · Capture")
image = None
if source == "Sample scene":
    c1, c2 = st.columns([1, 3])
    with c1:
        seed = st.number_input("Seed", 0, 10_000, 7)
        if st.button("Generate sample", type="primary"):
            rng = random.Random(int(seed))
            rb = render_board(random_position(rng), 640, 0, rng)
            st.session_state.image = render_scene(rb, rng).image
            st.session_state.truth = rb.fen
    image = st.session_state.image
    with c2:
        if image is None:
            st.info("Click **Generate sample** to synthesise a photo of a board, or choose another input.")
        elif st.session_state.get("truth"):
            st.caption(f"Ground truth placement: `{st.session_state.truth}`")
elif source == "Upload image":
    up = st.file_uploader("Photo or screenshot of a chessboard", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if up is not None:
        image = decode_upload(up.getvalue())
elif source == "Camera snapshot":
    snap = st.camera_input("Point the camera at the board: whole board in view, from about 45 degrees")
    if snap is not None:
        image = decode_upload(snap.getvalue())
elif source == "Live camera (webcam or phone)":
    kind = st.radio("Camera", ["Laptop webcam", "Phone (IP Webcam app)"], horizontal=True)
    video_src = None
    if kind == "Laptop webcam":
        video_src = int(st.number_input("Camera index", 0, 8, 0))
    else:
        st.caption("On the phone: open **IP Webcam**, tap *Start server*, and type the address it shows. "
                   "The phone and this computer must be on the same Wi-Fi.")
        addr = st.text_input("Phone address", st.session_state.get("ip_addr", ""),
                             placeholder="192.168.1.5:8080")
        st.session_state.ip_addr = addr
        if addr.strip():
            try:
                video_src = ip_webcam_video_url(addr)
            except ValueError as exc:
                st.error(str(exc))
            if video_src and st.button("Take photo (full resolution)", type="primary"):
                try:
                    st.session_state.last_frame = grab_ip_webcam_photo(addr)
                except RuntimeError as exc:
                    st.error(str(exc))
    run = st.toggle("Live preview (switch off to analyse the last frame)", disabled=video_src is None)
    placeholder = st.empty()
    if run and video_src is not None:
        try:
            cap = open_camera(video_src)
        except RuntimeError as exc:
            st.error(f"{exc}. Check the camera index, or that IP Webcam is running at that address.")
        else:
            from chessvision.board_detection import find_board_corners
            try:
                while run:
                    frame = read_frame(cap)
                    if frame is None:
                        st.error("Camera read failed.")
                        break
                    st.session_state.last_frame = frame
                    corners = find_board_corners(frame, max_dim=480)
                    shown = draw_corners(frame, corners) if corners is not None else frame
                    placeholder.image(to_rgb(shown), channels="RGB", width="stretch")
                    time.sleep(0.05)
            finally:
                cap.release()
    image = st.session_state.last_frame
    if image is not None and not run:
        placeholder.image(to_rgb(image), caption="Last captured frame", width="stretch")
elif source == "Live webcam (WebRTC)":
    ctx = webrtc_streamer(key="cv", media_stream_constraints={"video": True, "audio": False})
    if ctx.video_receiver and st.button("Grab current frame"):
        frame = ctx.video_receiver.get_frame(timeout=2)
        st.session_state.last_frame = frame.to_ndarray(format="bgr24")
    image = st.session_state.last_frame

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
    img_key = (hash(image.tobytes()), detector.name, conf, orientation, rectified,
               None if corners is None else corners.tobytes())
    clicked = st.button("Detect board and pieces", type="primary")
    if clicked or st.session_state.get("img_key") != img_key:
        st.session_state.img_key = img_key
        res = analyze(image, detector, corners=corners, orientation=orientation, conf=conf,
                      rectified=rectified)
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
                         caption=f"Rectified board · orientation {res.orientation}°"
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
                        "If that is wrong, set **Board orientation** in the sidebar.")
            for sq, d in res.table.items():
                if d.corrected_from:
                    st.warning(f"{sq} looked like a second {SYMBOL_TO_NAME[d.corrected_from].replace('_', ' ')}, so it "
                               f"was changed to the next best guess: {SYMBOL_TO_NAME[d.symbol].replace('_', ' ')}. "
                               "Please check both squares.")
            with st.expander("Detections (sorted by confidence)"):
                rows = [{"square": sq, "piece": SYMBOL_TO_NAME[d.symbol], "symbol": d.symbol,
                         "confidence": round(d.confidence, 3)} for sq, d in res.table.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                if res.conflicts:
                    st.warning("Rejected lower-confidence duplicates: " +
                               ", ".join(f"{sq}:{d.symbol}({d.confidence:.2f})" for sq, d in res.conflicts))
else:
    st.info("Provide an image to start.")

# ------------------------------------------------------------------ correction
st.header("3 · Correct & complete the position")
left, right = st.columns([1, 1])
with left:
    placement = st.text_input("Piece placement (FEN field 1)", st.session_state.placement)
    try:
        board_matrix = placement_to_board(placement)
        if placement != st.session_state.placement:
            st.session_state.placement = board_to_placement(board_matrix)
    except ValueError as exc:
        st.error(f"Invalid placement: {exc}")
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
            st.rerun()

    st.caption("Metadata that a single image cannot show")
    m1, m2 = st.columns(2)
    with m1:
        side = st.radio("Side to move", ["White", "Black"], horizontal=True)
        ep = st.text_input("En-passant target square", "-")
    with m2:
        rights = st.multiselect("Castling rights", ["K", "Q", "k", "q"],
                                default=[c for c in st.session_state.castling if c in "KQkq"])
        hm = st.number_input("Half-move clock", 0, 200, 0)
        fm = st.number_input("Full-move number", 1, 500, 1)
    meta = PositionMeta("w" if side == "White" else "b", "".join(rights) or "-", ep.strip() or "-", hm, fm)
    fen = board_to_fen(board_matrix, meta)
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
tab_engine, tab_search, tab_metrics = st.tabs(["Best move", "Search algorithms (BFS / DFS / Greedy)",
                                                "Model metrics"])
with tab_engine:
    c1, c2, c3 = st.columns(3)
    think = c1.slider("Stockfish think time (s)", 0.1, 5.0, 0.5, 0.1)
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

with tab_metrics:
    result_files = {"Square classifier": "results.json",
                    "YOLOv8, on this PC's test set (fonts unseen in training)": "results_yolo.json",
                    "YOLOv8, on Colab's test set": "results_yolo_colab.json",
                    "YOLOv8 for real photos (ChessReD)": "results_photo.json",
                    "YOLOv8 for real photos (our own set)": "results_own.json"}
    result_files = {k: v for k, v in result_files.items() if os.path.exists(os.path.join(ROOT, "docs", v))}
    which = st.radio("Evaluation", list(result_files), horizontal=True) if result_files else None
    path = os.path.join(ROOT, "docs", result_files[which]) if which else ""
    if os.path.exists(path):
        with open(path) as fh:
            results = json.load(fh)
        st.write(f"Detector evaluated: **{results['detector']}**")
        for key, title in [("rectified_test", "Held-out rectified boards"),
                           ("scenes_end_to_end", "Camera-like scenes (end to end)")]:
            if key in results:
                r = results[key]
                st.subheader(title)
                cols = st.columns(5)
                cols[0].metric("Precision", f"{r['piece_precision']:.3f}")
                cols[1].metric("Recall", f"{r['piece_recall']:.3f}")
                cols[2].metric("Per-square acc.", f"{r['per_square_accuracy']:.3f}")
                cols[3].metric("Exact-board acc.", f"{r['exact_board_accuracy']:.3f}")
                cols[4].metric("Inference", f"{r['mean_inference_ms']} ms")
                pc = pd.DataFrame(r["per_class"]).T.reset_index(names="class")
                st.dataframe(pc, hide_index=True, width="stretch")
        for key, title in [("orientation_auto", "Real photos, end to end (orientation found automatically)"),
                           ("orientation_set", "Real photos, end to end (orientation given)")]:
            if key in results:
                r = results[key]
                st.subheader(f"{title}: {r['boards']} held-out photos")
                cols = st.columns(5)
                cols[0].metric("Precision", f"{r['piece_precision']:.3f}")
                cols[1].metric("Recall", f"{r['piece_recall']:.3f}")
                cols[2].metric("Per-square acc.", f"{r['per_square_accuracy']:.3f}")
                cols[3].metric("Exact-board acc.", f"{r['exact_board_accuracy']:.3f}")
                cols[4].metric("At most 1 error", f"{r['at_most_1_error']:.3f}")
        if "board_found_rate" in results:
            st.caption(f"Board found in {results['board_found_rate']:.0%} of photos · "
                       f"{results['mean_total_ms']} ms per photo on Colab's CPU · "
                       f"confidence threshold {results['conf']}")
    else:
        st.info("Run `python scripts/evaluate.py` to produce metrics.")
    st.caption(f"PyTorch available: {torch_available()} · WebRTC available: {HAVE_WEBRTC}")
