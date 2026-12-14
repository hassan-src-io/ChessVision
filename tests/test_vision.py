import os
import random

import numpy as np
import pytest

from chessvision.board_detection import (detect_and_warp, light_square_parity, order_corners,
                                         warp_board)
from chessvision.features import cell_features, hog
from chessvision.mlp import MLP
from chessvision.synth import random_position, render_board, render_scene, to_yolo_lines


def test_order_corners():
    pts = np.array([[100, 0], [0, 0], [0, 100], [100, 100]], np.float32)
    assert order_corners(pts).tolist() == [[0, 0], [100, 0], [100, 100], [0, 100]]


def test_render_board_labels_match_fen():
    rng = random.Random(0)
    fen = random_position(rng)
    rb = render_board(fen, 640, 0, rng)
    n_pieces = sum(ch.isalpha() for ch in fen)
    assert len(rb.labels) == n_pieces
    for line in to_yolo_lines(rb.labels, 640):
        cls, cx, cy, w, h = line.split()
        assert 0 <= int(cls) < 12 and all(0 <= float(v) <= 1 for v in (cx, cy, w, h))


@pytest.mark.parametrize("seed", range(6))
def test_board_localisation_on_synthetic_scenes(seed):
    rng = random.Random(100 + seed)
    rb = render_board(random_position(rng), 640, 0, rng)
    scene = render_scene(rb, rng)
    warped, corners = detect_and_warp(scene.image, 640)
    assert warped is not None
    side = np.linalg.norm(scene.corners[0] - scene.corners[1])
    err = np.mean(np.linalg.norm(corners - scene.corners, axis=1)) / side
    assert err < 0.03, f"corner error {err:.3f}"


def test_light_square_parity():
    rng = random.Random(5)
    rb = render_board("8/8/8/8/8/8/8/8", 640, 0, rng)
    assert light_square_parity(rb.image) is True
    assert light_square_parity(np.rot90(rb.image).copy()) is False


def test_warp_identity():
    img = np.random.randint(0, 255, (200, 200, 3), np.uint8)
    corners = np.array([[0, 0], [199, 0], [199, 199], [0, 199]], np.float32)
    warped, _ = warp_board(img, corners, 200)
    assert np.abs(warped.astype(int) - img.astype(int)).mean() < 1


def test_features_shape():
    assert hog(np.zeros((48, 48), np.uint8)).shape == (900,)
    assert cell_features(np.zeros((80, 80, 3), np.uint8)).shape == (1061,)


def test_mlp_learns_simple_problem(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 2)).astype(np.float32)
    y = ((X[:, 0] * X[:, 1]) > 0).astype(np.int64)  # XOR-like quadrants
    m = MLP(2, [32], 2, seed=0)
    m.fit(X, y, epochs=60, batch=32, lr=0.01, verbose=False)
    assert (m.predict(X) == y).mean() > 0.9
    path = tmp_path / "m.npz"
    m.save(str(path))
    m2 = MLP.load(str(path))
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X))


MODEL = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "square_mlp.npz")


@pytest.mark.skipif(not os.path.exists(MODEL), reason="square classifier not trained")
def test_pipeline_end_to_end():
    from chessvision.detector import SquareClassifierDetector
    from chessvision.pipeline import analyze

    det = SquareClassifierDetector(MODEL)
    rng = random.Random(42)
    correct = total = 0
    for _ in range(5):
        fen = random_position(rng)
        rb = render_board(fen, 640, 0, rng)
        res = analyze(render_scene(rb, rng).image, det, orientation=0)
        assert res.ok
        from chessvision.fen import placement_to_board
        truth = placement_to_board(fen)
        correct += sum(res.board[r][c] == truth[r][c] for r in range(8) for c in range(8))
        total += 64
    assert correct / total > 0.95


def test_yolo_postprocess_decodes_and_suppresses():
    from chessvision.detector import yolo_postprocess
    out = np.zeros((1, 16, 3), np.float32)
    # Two overlapping white-queen boxes (NMS keeps the stronger) and one black king.
    out[0, :4, 0] = [52, 52, 40, 40]; out[0, 4 + 4, 0] = 0.9
    out[0, :4, 1] = [53, 53, 40, 40]; out[0, 4 + 4, 1] = 0.6
    out[0, :4, 2] = [364, 364, 40, 40]; out[0, 4 + 11, 2] = 0.8
    dets = yolo_postprocess(out, 832, 832, 416, conf=0.25, iou=0.5)
    assert [d.symbol for d in dets] == ["Q", "k"]
    x1, y1, x2, y2 = dets[0].box
    assert abs(x1 - 64) < 1e-3 and abs(x2 - 144) < 1e-3  # scaled by 832/416
