"""
chessvision/ui/position_panel.py   (owner: M2)
=============================================
The "Position" tab of the app. It:
  * builds the board from Module 1's detections (with a rotation setting),
  * lets the user CLICK a square and change its piece (fixing detector mistakes),
  * collects the metadata a photo cannot show (side to move, castling, ...),
  * shows the FEN string and whether it is a legal position.

Contract: render(state) READS state.detections (from M1) and WRITES ONLY
state.board, state.meta, state.rotation, state.fen and state.fen_valid.

How Streamlit works (important for understanding this file)
-----------------------------------------------------------
Streamlit re-runs the WHOLE script from top to bottom after every click.
* Values we need to keep between runs live in st.session_state.
* A widget created with key="pp_side" stores its value in
  st.session_state["pp_side"]. To change a widget from code we set that key
  inside a CALLBACK (on_click / on_change). Callbacks run BEFORE the next
  re-run, which is the only safe moment to change a widget's value.
* Every key owned by this panel starts with "pp_" so it never clashes with
  the camera ("cam_") or analysis ("an_") panels.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import streamlit as st

from chessvision.contracts import PIECES, AppState, PositionMeta
from chessvision.position.board import empty_board, get_piece, set_piece, square_to_rc
from chessvision.position.fen import START_FEN, FenError, board_to_fen, parse_fen
from chessvision.position.mapping import VALID_ROTATIONS, confidence_grid, map_to_board
from chessvision.position.meta import suggest_castling, validate_meta
from chessvision.position.pipeline import run_pipeline_detailed
from chessvision.position.validate import game_status, validate_fen
from chessvision.ui.theme import (
    COLORS, GLYPHS, PIECE_NAMES, board_css, pills, square_button_key,
)

CASTLE_LABELS = {"K": "White O-O", "Q": "White O-O-O", "k": "Black O-O", "q": "Black O-O-O"}


# =====================================================================
# Moving values between PositionMeta and the widgets
# =====================================================================

def _set_meta_widgets(meta: PositionMeta) -> None:
    """Push a PositionMeta INTO the widgets (call only from a callback or _init)."""
    ss = st.session_state
    ss["pp_side"] = meta.side_to_move
    for ch in "KQkq":
        ss[f"pp_castle_{ch}"] = ch in meta.castling
    ss["pp_ep"] = meta.en_passant
    ss["pp_half"] = meta.halfmove
    ss["pp_full"] = meta.fullmove


def _read_meta_widgets() -> PositionMeta:
    """Build a PositionMeta FROM the current widget values."""
    ss = st.session_state
    castling = "".join(ch for ch in "KQkq" if ss.get(f"pp_castle_{ch}")) or "-"
    return PositionMeta(
        side_to_move=ss.get("pp_side", "w"),
        castling=castling,
        en_passant=ss.get("pp_ep", "-"),
        halfmove=int(ss.get("pp_half", 0)),
        fullmove=int(ss.get("pp_full", 1)),
    )


def _init(state: AppState) -> None:
    """First run only: create this panel's session_state keys."""
    ss = st.session_state
    if ss.get("pp_ready"):
        return
    ss["pp_ready"] = True
    ss["pp_selected"] = None        # square currently selected for editing
    ss["pp_conflicts"] = []         # Conflict list from the last mapping
    ss["pp_conf"] = None            # 8x8 confidence grid from the last mapping
    ss["pp_rotation"] = state.rotation
    ss["pp_fen_input"] = ""
    ss["pp_piece_choice"] = ""
    ss["pp_show_conf"] = True
    _set_meta_widgets(state.meta)


def _flash(kind: str, text: str) -> None:
    """Remember a one-time message to show on the next run."""
    st.session_state["pp_flash"] = (kind, text)


# =====================================================================
# Callbacks (run BEFORE the next re-run)
# =====================================================================

def _cb_from_detections(state: AppState) -> None:
    """DSA in action: map_to_board uses a hash table square -> best detection."""
    rotation = st.session_state["pp_rotation"]
    board, conflicts = map_to_board(state.detections, rotation)
    state.board = board
    st.session_state["pp_conflicts"] = conflicts
    st.session_state["pp_conf"] = confidence_grid(state.detections, rotation)
    st.session_state["pp_selected"] = None
    # Suggest castling rights from where the kings and rooks stand.
    state.meta = replace(_read_meta_widgets(), castling=suggest_castling(board))
    _set_meta_widgets(state.meta)
    _flash("success", f"Board built from {len(state.detections)} detections.")


def _cb_rotation(state: AppState) -> None:
    state.rotation = st.session_state["pp_rotation"]
    if state.detections:             # re-map automatically with the new rotation
        _cb_from_detections(state)


def _load_fen_text(state: AppState, text: str) -> None:
    try:
        board, meta = parse_fen(text)
    except FenError as exc:
        _flash("error", f"Could not load FEN: {exc}")
        return
    state.board, state.meta = board, meta
    _set_meta_widgets(meta)
    st.session_state["pp_conf"] = None
    st.session_state["pp_conflicts"] = []
    st.session_state["pp_selected"] = None
    _flash("success", "FEN loaded.")


def _cb_load_fen(state: AppState) -> None:
    _load_fen_text(state, st.session_state["pp_fen_input"].strip())


def _cb_start(state: AppState) -> None:
    _load_fen_text(state, START_FEN)


def _cb_clear(state: AppState) -> None:
    state.board = empty_board()
    state.meta = PositionMeta()
    _set_meta_widgets(state.meta)
    st.session_state["pp_conf"] = None
    st.session_state["pp_conflicts"] = []
    st.session_state["pp_selected"] = None


def _cb_select(state: AppState, square: str) -> None:
    """Clicking a square selects it; clicking it again deselects it."""
    if st.session_state["pp_selected"] == square:
        st.session_state["pp_selected"] = None
        return
    st.session_state["pp_selected"] = square
    board = state.board if state.board is not None else empty_board()
    st.session_state["pp_piece_choice"] = get_piece(board, square) or ""


def _set_selected_square(state: AppState, piece: str | None) -> None:
    square = st.session_state["pp_selected"]
    if square is None:
        return
    if state.board is None:
        state.board = empty_board()
    set_piece(state.board, square, piece)
    grid = st.session_state.get("pp_conf")
    if grid is not None:             # a hand-edited square is no longer "uncertain"
        r, c = square_to_rc(square)
        grid[r][c] = None


def _cb_apply_piece(state: AppState) -> None:
    _set_selected_square(state, st.session_state["pp_piece_choice"] or None)


def _cb_clear_square(state: AppState) -> None:
    _set_selected_square(state, None)
    st.session_state["pp_piece_choice"] = ""


def _cb_suggest_castling(state: AppState) -> None:
    board = state.board if state.board is not None else empty_board()
    rights = suggest_castling(board)
    for ch in "KQkq":
        st.session_state[f"pp_castle_{ch}"] = ch in rights


def _cb_reset(state: AppState) -> None:
    """Reset everything this panel owns (M2 fields + pp_ keys)."""
    state.board, state.meta, state.rotation = None, PositionMeta(), 0
    state.fen, state.fen_valid = None, False
    for key in [k for k in st.session_state.keys() if str(k).startswith("pp_")]:
        del st.session_state[key]


# =====================================================================
# Drawing helpers
# =====================================================================

def _draw_board(state: AppState) -> None:
    """64 buttons styled as a chessboard (White at the bottom)."""
    board = state.board if state.board is not None else empty_board()
    selected = st.session_state["pp_selected"]
    conf = None
    conf = st.session_state["pp_conf"] if st.session_state.get("pp_show_conf") else None
    st.markdown(board_css(board, selected, conf), unsafe_allow_html=True)

    with st.container(key="pp_board"):
        for r in range(8):
            cols = st.columns([0.35] + [1] * 8)
            cols[0].markdown(f'<div class="cv-coord" style="padding-top:35%">{8 - r}</div>',
                             unsafe_allow_html=True)
            for c in range(8):
                sq = "abcdefgh"[c] + str(8 - r)
                piece = board[r][c]
                cols[c + 1].button(
                    GLYPHS[piece] if piece else " ",      # non-breaking space = empty
                    key=square_button_key(sq),
                    width="stretch",                           # fill the whole column
                    on_click=_cb_select, args=(state, sq),
                )
        files = st.columns([0.35] + [1] * 8)
        for c, f in enumerate("abcdefgh"):
            files[c + 1].markdown(f'<div class="cv-coord">{f}</div>', unsafe_allow_html=True)


def _draw_editor(state: AppState) -> None:
    st.markdown("**Edit a square**")
    square = st.session_state["pp_selected"]
    if not square:
        st.caption("Click any square on the board to change its piece.")
        return
    st.selectbox(
        f"Piece on {square}", [""] + PIECES, key="pp_piece_choice",
        format_func=lambda p: "Empty" if not p else f"{GLYPHS[p]}  {PIECE_NAMES[p]}",
    )
    a, b = st.columns(2)
    a.button("Apply", type="primary", on_click=_cb_apply_piece, args=(state,),
             width="stretch")
    b.button("Clear square", on_click=_cb_clear_square, args=(state,),
             width="stretch")


def _draw_meta_controls(state: AppState) -> None:
    st.markdown("**Game information** — a photo cannot show these")
    st.radio("Side to move", ["w", "b"], key="pp_side", horizontal=True,
             format_func=lambda s: "White" if s == "w" else "Black")

    st.caption("Castling rights")
    cols = st.columns(2)
    for i, ch in enumerate("KQkq"):
        cols[i % 2].checkbox(CASTLE_LABELS[ch], key=f"pp_castle_{ch}")
    st.button("Suggest castling from the board", on_click=_cb_suggest_castling, args=(state,))

    # En passant target is on rank 6 when White moves, rank 3 when Black moves.
    rank = "6" if st.session_state["pp_side"] == "w" else "3"
    ep_options = ["-"] + [f + rank for f in "abcdefgh"]
    if st.session_state.get("pp_ep") not in ep_options:
        st.session_state["pp_ep"] = "-"      # allowed: the widget is not drawn yet
    st.selectbox("En passant square", ep_options, key="pp_ep")

    h, f = st.columns(2)
    h.number_input("Halfmove clock", min_value=0, step=1, key="pp_half")
    f.number_input("Fullmove number", min_value=1, step=1, key="pp_full")


def _draw_photo_pipeline(state: AppState) -> None:
    """Upload a photo and run the WHOLE pipeline (needs Module 1 merged)."""
    upload = st.file_uploader("Board photo", type=["jpg", "jpeg", "png"], key="pp_upload")
    if upload is None:
        st.caption("Upload a photo of a board to run rectify → detect → map → FEN → validate.")
        return
    if not st.button("Run pipeline", key="pp_run"):
        return
    import cv2  # imported here so the panel still loads if OpenCV is missing

    frame = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    rotation = st.session_state["pp_rotation"]
    try:
        out = run_pipeline_detailed(frame, rotation, _read_meta_widgets())
    except RuntimeError as exc:                     # Module 1 not merged yet
        st.warning(str(exc))
        return
    if out.rectified is None or not out.rectified.found:
        st.error("No chessboard found. Try a straighter, brighter photo.")
        return
    state.board = out.board
    st.session_state["pp_conflicts"] = out.conflicts
    st.session_state["pp_conf"] = confidence_grid(out.detections, rotation)
    st.image(out.rectified.image, channels="BGR", caption="Rectified board", width=320)
    st.caption(" · ".join(f"{k}: {v:.0f} ms" for k, v in out.timings_ms.items()))


def _update_fen(state: AppState) -> list[str]:
    """Write state.meta/rotation/fen/fen_valid from the current UI. Returns errors."""
    state.meta = _read_meta_widgets()
    state.rotation = st.session_state["pp_rotation"]
    if state.board is None:
        state.fen, state.fen_valid = None, False
        return []
    state.fen = board_to_fen(state.board, state.meta)          # our RLE encoder
    ok, errors = validate_fen(state.fen)                         # python-chess
    meta_errors = validate_meta(state.meta)
    state.fen_valid = ok and not meta_errors
    return meta_errors + errors


def _draw_fen_and_validation(state: AppState, errors: list[str]) -> None:
    st.markdown("**FEN**")
    if state.fen is None:
        st.info("No position yet. Build it from detections, paste a FEN, or press Start position.")
        return
    st.code(state.fen, language=None)
    if state.fen_valid:
        st.success("Legal position — ready for analysis.")
        status = game_status(state.fen)
        if status:
            st.info(f"Game status: **{status}**")
    else:
        for e in errors:
            st.error(e)

    conflicts = st.session_state.get("pp_conflicts") or []
    if conflicts:
        with st.expander(f"⚠ {len(conflicts)} square(s) had two detections"):
            st.caption("The detection with the higher confidence was kept (hash-table rule).")
            for cf in conflicts:
                st.write("•", cf.describe())


# =====================================================================
# Public entry point (called by app.py)
# =====================================================================

def render(state: AppState) -> None:
    _init(state)
    st.subheader("♟ Position")
    pills("DSA · 2D array", "DSA · hash table", "DSA · run-length encoding",
          "Maths · pixel → grid", "AI · perception → symbolic state")

    if "pp_flash" in st.session_state:                     # one-time messages
        kind, text = st.session_state.pop("pp_flash")
        getattr(st, kind)(text)

    # ---- Where does the position come from? ----
    c1, c2, c3, c4 = st.columns([2.2, 1.2, 1.2, 1.2])
    c1.button("Build board from detections", type="primary", disabled=not state.detections,
              on_click=_cb_from_detections, args=(state,), width="stretch",
              help="Uses Module 1's detections from the Camera tab.")
    c2.selectbox("Rotation", VALID_ROTATIONS, key="pp_rotation", label_visibility="collapsed",
                 format_func=lambda d: f"Rotation {d}°", on_change=_cb_rotation, args=(state,))
    c3.button("Start position", on_click=_cb_start, args=(state,), width="stretch")
    c4.button("Clear board", on_click=_cb_clear, args=(state,), width="stretch")

    with st.expander("Paste a FEN (works without the camera)"):
        st.text_input("FEN", key="pp_fen_input", placeholder=START_FEN)
        st.button("Load FEN", on_click=_cb_load_fen, args=(state,))
    with st.expander("Run the full pipeline on a photo"):
        _draw_photo_pipeline(state)

    # ---- Board on the left, controls on the right ----
    left, right = st.columns([3, 2], gap="large")
    with left:
        _draw_board(state)
        st.checkbox("Show detection confidence", key="pp_show_conf")
        st.markdown(
            f'<span class="cv-pill" style="border-color:{COLORS["ok"]}">≥ 0.75 sure</span>'
            f'<span class="cv-pill" style="border-color:{COLORS["warn"]}">0.50–0.75 check</span>'
            f'<span class="cv-pill" style="border-color:{COLORS["bad"]}">&lt; 0.50 likely wrong</span>',
            unsafe_allow_html=True)
    with right:
        _draw_editor(state)
        st.divider()
        _draw_meta_controls(state)

    # ---- Compute FEN + validation from everything above ----
    errors = _update_fen(state)
    st.divider()
    _draw_fen_and_validation(state, errors)
    st.button("↺ Reset position panel", on_click=_cb_reset, args=(state,))
