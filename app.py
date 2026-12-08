"""
app.py  -  ChessVision application shell (owner: M2)
====================================================
Run with:   streamlit run app.py

What this file does
-------------------
1. Sets up the page and the theme.
2. Keeps ONE AppState object in st.session_state, shared by all panels.
3. Shows the three panels in tabs:
       Camera   (M1: chessvision/ui/camera_panel.py)
       Position (M2: chessvision/ui/position_panel.py)
       Analysis (M3: chessvision/ui/analysis_panel.py)
4. If a teammate's panel is not merged yet, shows a friendly placeholder
   instead of crashing. This is how each person can run the app alone.

app.py only IMPORTS panels and never contains panel code, so adding UI
never means editing someone else's file (no merge conflicts).
"""
import importlib

import streamlit as st

from chessvision.contracts import AppState
from chessvision.ui.theme import apply_theme, hero

# Must be the FIRST Streamlit command.
st.set_page_config(page_title="ChessVision", page_icon="♟", layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()

# (tab label, module path, owner) - the order is the pipeline order
PANELS = [
    ("📷  Camera", "chessvision.ui.camera_panel", "Module 1 · Vision"),
    ("♟  Position", "chessvision.ui.position_panel", "Module 2 · Position"),
    ("🧠  Analysis", "chessvision.ui.analysis_panel", "Module 3 · Search & Engine"),
]


def get_state() -> AppState:
    """The single shared AppState (survives Streamlit re-runs)."""
    if "app_state" not in st.session_state:
        st.session_state.app_state = AppState()
    return st.session_state.app_state


def render_panel(module_path: str, owner: str, state: AppState) -> None:
    """Import a panel module and call its render(state).

    If the panel FILE does not exist yet we show a placeholder. Any other
    error (a real bug inside the panel) is shown with its traceback so the
    owner can fix it, without taking down the other two tabs.
    """
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name == module_path:                    # the panel file itself is missing
            st.info(f"**{owner}** panel is not merged yet. "
                    "It will appear here after its pull request is merged.")
            return
        raise                                          # a missing dependency: show it
    try:
        module.render(state)
    except Exception as exc:  # noqa: BLE001 - keep the other panels alive
        st.error(f"{owner} panel crashed: {exc}")
        st.exception(exc)


def pipeline_strip(state: AppState) -> None:
    """Shows how far the current position has travelled through the pipeline."""
    steps = [
        ("Board found", bool(state.rectified and state.rectified.found)),
        (f"{len(state.detections)} pieces detected", bool(state.detections)),
        ("Board built", state.board is not None),
        ("Legal FEN", state.fen_valid),
        ("Move suggested", state.engine_result is not None),
    ]
    html = "".join(f'<span class="cv-step {"done" if ok else ""}">{"✓" if ok else "○"} {name}</span>'
                   for name, ok in steps)
    st.markdown(f'<div class="cv-steps">{html}</div>', unsafe_allow_html=True)


def sidebar(state: AppState) -> None:
    with st.sidebar:
        st.markdown("### ♟ ChessVision")
        st.caption("Photo → board → FEN → best move")
        st.markdown("**Current FEN**")
        st.code(state.fen or "—", language=None)
        st.markdown("**How to use**")
        st.markdown(
            "1. **Camera**: capture the board.\n"
            "2. **Position**: build the board, fix any square, set whose turn it is.\n"
            "3. **Analysis**: compare BFS / DFS / Greedy and get Stockfish's move."
        )
        st.divider()
        st.caption("DSA Lab + AI Lab project · Python · Streamlit")


def main() -> None:
    state = get_state()
    hero("Chess<span class='cv-gold'>Vision</span>",
         "Real-time chessboard recognition, FEN generation and AI move prediction")
    strip_slot = st.empty()        # reserve a place; we fill it AFTER the panels ran

    tabs = st.tabs([label for label, _, _ in PANELS])
    for tab, (_, module_path, owner) in zip(tabs, PANELS):
        with tab:
            render_panel(module_path, owner, state)

    # Drawn last, so they show the state AFTER this run's panel updates.
    with strip_slot.container():
        pipeline_strip(state)
    sidebar(state)


main()
