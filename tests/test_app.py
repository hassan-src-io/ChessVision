"""The dashboard works from a phone photo to a position, with a local server standing in for the phone."""
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
PHOTOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photos")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def by_label(elements, label):
    return next((e for e in elements if e.label == label), None)


def run(at):
    at.run()
    assert not at.exception
    return at


@pytest.fixture
def phone():
    """A fake IP Webcam that returns a real photo of our board at /shot.jpg."""
    with open(os.path.join(PHOTOS, "position1.jpg"), "rb") as fh:
        jpg = fh.read()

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


def test_phone_photo_is_captured_and_analysed(phone):
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.text_input, "Phone address").set_value(phone)
    run(at)
    assert at.session_state["preview"] is True                       # on by itself once the phone answers
    by_label(at.button, "Take photo (full resolution)").click()     # must also stop the preview
    run(at)
    assert at.session_state["preview"] is False
    assert at.code[0].value == "rnb1kbnr/ppp1pppp/8/q7/8/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 1"


def test_saved_photo_is_a_backup_and_a_new_phone_photo_replaces_it(phone):
    with open(os.path.join(PHOTOS, "position3.jpg"), "rb") as fh:
        data = fh.read()
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.get("file_uploader"), "Photo of the board").set_value(("board.jpg", data, "image/jpeg"))
    run(at)
    assert at.session_state["placement"] == "6k1/5ppp/8/8/8/8/5PPP/3R2K1"
    by_label(at.text_input, "Phone address").set_value(phone)
    run(at)
    by_label(at.button, "Take photo (full resolution)").click()
    run(at)
    assert at.session_state["placement"].startswith("rnb1kbnr/")


def test_unreachable_phone_gives_a_message():
    at = run(AppTest.from_file(APP, default_timeout=60))
    by_label(at.text_input, "Phone address").set_value("127.0.0.1:9")
    run(at)
    assert at.session_state["preview"] is False
    assert any("Could not reach the phone" in e.value for e in at.error)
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


def test_orientation_choices_and_fen_label():
    at = run(AppTest.from_file(APP, default_timeout=60))
    assert by_label(at.selectbox, "Board orientation").options == ["auto", "white at bottom", "black at bottom"]
    assert any(m.value == "**FEN Notation:**" for m in at.markdown)
