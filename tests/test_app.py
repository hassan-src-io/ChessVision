"""The dashboard opens without errors and suggests the right detector for each kind of input."""
import os

import pytest

from chessvision.detector import available_detectors

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.mark.skipif("photo" not in available_detectors(), reason="photo model not present")
def test_detector_default_follows_the_input():
    def detector_box(at):
        return next(s for s in at.selectbox if s.label == "Piece detector")

    def choose_input(at, value):
        next(r for r in at.radio if r.label == "Input").set_value(value)
        at.run()
        assert not at.exception

    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert detector_box(at).value == available_detectors()[0]       # sample scenes are flat drawings
    choose_input(at, "Upload image")
    assert detector_box(at).value == "photo"                        # photos show real pieces
    detector_box(at).set_value("mlp")                               # the user can still choose another one
    at.run()
    assert detector_box(at).value == "mlp"
    choose_input(at, "Sample scene")
    assert detector_box(at).value == available_detectors()[0]
