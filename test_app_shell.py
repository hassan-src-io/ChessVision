"""Day 5 tests: the app starts, panels render, and the position panel works.

Streamlit's AppTest runs app.py WITHOUT a browser, so this works in CI.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from chessvision.contracts import AppState
from chessvision.position.fen import START_FEN, fen_to_board
from chessvision.ui.theme import board_css, confidence_color

from .conftest import dets_from_board

APP = str(Path(__file__).resolve().parents[2] / "app.py")


def run_app(state: AppState | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    if state is not None:
        at.session_state["app_state"] = state
    return at.run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_app_starts_without_errors():
    at = run_app()
    assert not at.exception
    assert [t.label.strip() for t in at.tabs] == ["📷  Camera", "♟  Position", "🧠  Analysis"]


def test_start_position_button_gives_valid_fen():
    at = run_app()
    button(at, "Start position").click().run()
    state = at.session_state["app_state"]
    assert state.fen == START_FEN and state.fen_valid


def test_build_board_from_detections():
    state = AppState(detections=dets_from_board(fen_to_board(START_FEN)))
    at = run_app(state)
    button(at, "Build board from detections").click().run()
    state = at.session_state["app_state"]
    assert state.fen == START_FEN            # castling KQkq was suggested automatically
    assert state.fen_valid


def test_click_square_and_edit():
    at = run_app()
    button(at, "Start position").click().run()
    at.button(key="sq_e2").click().run()               # select e2
    at.selectbox(key="pp_piece_choice").set_value("").run()
    button(at, "Apply").click().run()
    assert at.session_state["app_state"].fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPP1PPP/")


def test_board_css_and_confidence_colours():
    css = board_css(fen_to_board(START_FEN), selected="e4")
    assert css.count(".st-key-sq_") == 64 and "inset" in css
    assert confidence_color(None) is None
    assert confidence_color(0.9) != confidence_color(0.6) != confidence_color(0.2)
