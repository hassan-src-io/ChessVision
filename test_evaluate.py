"""Day 6 tests for evaluate.py, using fake Module 1 functions and a temporary folder."""
import cv2
import numpy as np

from chessvision.contracts import BOARD_PX, RectifiedBoard
from chessvision.position.board import empty_board
from chessvision.position.evaluate import compare_boards, evaluate, format_markdown, main
from chessvision.position.fen import START_FEN, fen_to_board

from .conftest import dets_from_board

OTHER_FEN = "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"


def fake_rectify(frame):
    return RectifiedBoard(np.zeros((BOARD_PX, BOARD_PX, 3), np.uint8), [(0, 0)] * 4, True)


def fake_detect(image, conf=0.25):
    """Always 'sees' the start position."""
    return dets_from_board(fen_to_board(START_FEN))


def make_eval_dir(tmp_path):
    img = np.zeros((100, 100, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "b.jpg"), img)
    (tmp_path / "labels.csv").write_text(
        "image,fen,rotation,notes\n"
        f"a.jpg,{START_FEN},0,start\n"
        f"b.jpg,{OTHER_FEN},0,endgame\n"
        f"missing.jpg,{START_FEN},0,file does not exist\n",
        encoding="utf-8")
    return tmp_path


def test_compare_boards():
    start = fen_to_board(START_FEN)
    assert compare_boards(start, start) == 64
    assert compare_boards(empty_board(), start) == 32       # all 32 empty squares match


def test_evaluate_metrics(tmp_path):
    summary = evaluate(make_eval_dir(tmp_path), rectify_fn=fake_rectify, detect_fn=fake_detect)
    assert summary.n == 3
    a, b, missing = summary.results
    assert a.correct_squares == 64 and a.exact
    assert not b.exact and b.correct_squares < 64
    assert missing.correct_squares == 0 and "not found" in missing.note
    assert summary.exact_board_accuracy == 1 / 3
    assert "detect" in summary.mean_timings()
    report = format_markdown(summary)
    assert "Exact-board accuracy" in report and "a.jpg" in report


def test_main_writes_report(tmp_path, monkeypatch):
    # main() uses the REAL vision functions, so swap evaluate's pipeline for the fakes.
    import chessvision.position.evaluate as ev
    real = ev.run_pipeline_detailed
    monkeypatch.setattr(ev, "run_pipeline_detailed",
                        lambda frame, **kw: real(frame, **{**kw, "rectify_fn": fake_rectify,
                                                           "detect_fn": fake_detect}))
    out = tmp_path / "report.md"
    main(["--eval-dir", str(make_eval_dir(tmp_path)), "--out", str(out)])
    assert out.read_text(encoding="utf-8").startswith("### Evaluation")
