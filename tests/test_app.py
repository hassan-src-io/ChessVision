"""The dashboard works from a phone photo to a position, with a local server standing in for the phone."""
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import pytest

from chessvision.detector import available_detectors
from chessvision.synth import render_board, render_scene

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def by_label(elements, label):
    return next((e for e in elements if e.label == label), None)


def run(at):
    at.run()
    assert not at.exception
    return at


@pytest.fixture
def phone():
    """A fake IP Webcam that returns one picture of a board at /shot.jpg."""
    rng = random.Random(3)
    scene = render_scene(render_board(START, 640, 0, rng), rng).image
    jpg = cv2.imencode(".jpg", scene)[1].tobytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/shot.jpg" else 404)
            self.end_headers()
            if self.path == "/shot.jpg":
                self.wfile.write(jpg)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.skipif("photo" not in available_detectors(), reason="photo model not present")
def test_phone_photo_is_captured_and_analysed(phone):
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.text_input, "Phone address").set_value(phone)
    run(at)
    by_label(at.toggle, "Live preview (press Take photo when the board is in view)").set_value(True)
    by_label(at.button, "Take photo (full resolution)").click()     # must also stop the preview
    run(at)
    assert at.session_state["preview"] is False
    assert at.session_state["last_frame"] is not None
    assert at.session_state["result"].ok


def test_saved_photo_is_a_backup_and_a_new_phone_photo_replaces_it(phone):
    rng = random.Random(5)
    other = render_scene(render_board("4k3/8/8/8/8/8/8/4K3", 640, 0, rng), rng).image
    data = cv2.imencode(".png", other)[1].tobytes()
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.get("file_uploader"), "Photo of the board").set_value(("board.png", data, "image/png"))
    run(at)
    assert (at.session_state["last_frame"] == other).all()
    by_label(at.text_input, "Phone address").set_value(phone)
    run(at)
    by_label(at.button, "Take photo (full resolution)").click()
    run(at)
    frame = at.session_state["last_frame"]
    assert frame.shape != other.shape or (frame != other).any()


def test_unreachable_phone_gives_a_message():
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.text_input, "Phone address").set_value("127.0.0.1:9")
    run(at)
    by_label(at.button, "Take photo (full resolution)").click()
    run(at)
    assert any("Could not reach the phone" in e.value for e in at.error)


def test_advanced_options_are_hidden_but_remembered():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["placement"] = START
    at.session_state["castling"] = ["K", "Q", "k", "q"]
    run(at)
    assert at.code[0].value == START + " w KQkq - 0 1"
    for label in ("Piece placement (FEN field 1)", "En-passant target square"):
        assert by_label(at.text_input, label) is None

    by_label(at.toggle, "Advanced options").set_value(True)
    run(at)
    by_label(at.multiselect, "Castling rights").set_value(["K", "q"])
    by_label(at.number_input, "Full-move number").set_value(9)
    run(at)
    assert at.code[0].value == START + " w Kq - 0 9"
    by_label(at.toggle, "Advanced options").set_value(False)
    run(at)
    run(at)
    assert at.code[0].value == START + " w Kq - 0 9"
    by_label(at.toggle, "Advanced options").set_value(True)
    run(at)
    assert by_label(at.number_input, "Full-move number").value == 9
    by_label(at.text_input, "Piece placement (FEN field 1)").set_value("4k3/8/8/8/8/8/8/4K11R")
    run(at)
    assert at.session_state["placement"] == "4k3/8/8/8/8/8/8/4K2R"
    by_label(at.text_input, "Piece placement (FEN field 1)").set_value("4k3/8/8/8/8/8/8/4K11R")
    run(at)                                                 # the same position written differently


def test_correcting_a_king_updates_the_assumed_castling():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["placement"] = "4k3/8/8/8/8/8/8/4Q2R"
    run(at)
    by_label(at.selectbox, "Square").set_value("e1")
    run(at)
    by_label(at.selectbox, "Piece").select_index(6)          # K, white king
    run(at)
    by_label(at.button, "Apply").click()
    run(at)
    assert at.code[0].value == "4k3/8/8/8/8/8/8/4K2R w K - 0 1"


def test_removed_options_and_new_defaults():
    at = run(AppTest.from_file(APP, default_timeout=60))
    assert by_label(at.radio, "Input") is None
    assert by_label(at.selectbox, "Piece detector") is None
    assert [t.label for t in at.tabs] == ["Best move", "Search algorithms (BFS / DFS / Greedy)"]
    assert by_label(at.slider, "Stockfish think time (s)").value == 2.0
