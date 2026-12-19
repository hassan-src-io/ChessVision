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


def test_ip_webcam_urls():
    from chessvision.camera import ip_webcam_base, ip_webcam_shot_url, ip_webcam_video_url
    assert ip_webcam_base("192.168.1.5") == "http://192.168.1.5:8080"
    assert ip_webcam_base(" 192.168.1.5:8081 ") == "http://192.168.1.5:8081"
    assert ip_webcam_video_url("http://10.0.0.2:8080/") == "http://10.0.0.2:8080/video"
    assert ip_webcam_shot_url("http://10.0.0.2:8080/video") == "http://10.0.0.2:8080/shot.jpg"
    for bad in ("", "ftp://10.0.0.2", "http://"):
        with pytest.raises(ValueError):
            ip_webcam_base(bad)


def test_grab_ip_webcam_photo_from_local_server():
    """Serve /shot.jpg like IP Webcam does, from a local HTTP server."""
    import http.server
    import threading

    import cv2
    from chessvision.camera import grab_ip_webcam_photo

    img = np.zeros((60, 80, 3), np.uint8)
    img[:, 40:] = (0, 0, 255)
    jpg = cv2.imencode(".jpg", img)[1].tobytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/shot.jpg":
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        got = grab_ip_webcam_photo(f"127.0.0.1:{server.server_port}")
        assert got.shape == (60, 80, 3) and got[30, 70, 2] > 200
    finally:
        server.shutdown()
    with pytest.raises(RuntimeError):
        grab_ip_webcam_photo(f"127.0.0.1:{server.server_port}", timeout=1)


def test_available_detectors_default_first():
    from chessvision.detector import DEFAULT_ORDER, available_detectors, load_detector
    kinds = available_detectors()
    assert kinds == [k for k in DEFAULT_ORDER if k in kinds]
    if kinds:
        assert load_detector() is not None


def test_letterbox_roundtrip():
    from chessvision.detector import letterbox, yolo_postprocess
    img = np.zeros((300, 600, 3), np.uint8)
    padded, s, (px, py) = letterbox(img, 416)
    assert padded.shape == (416, 416, 3) and px == 0 and py > 0
    # A box centred at photo (300, 150), 60x60, expressed in model coordinates.
    out = np.zeros((1, 16, 1), np.float32)
    out[0, :4, 0] = [300 * s + px, 150 * s + py, 60 * s, 60 * s]; out[0, 4, 0] = 0.9
    (d,) = yolo_postprocess(out, 0, 0, 416, scale=s, pad=(px, py))
    assert np.allclose(d.box, (270, 120, 330, 180), atol=1e-3)


def test_one_king_per_side():
    from chessvision.constants import CLASS_SYMBOLS
    from chessvision.detector import Detection
    from chessvision.square_mapping import one_king_per_side

    def det(symbol, conf, col, second=None):
        scores = [0.0] * 12
        scores[CLASS_SYMBOLS.index(symbol)] = conf
        if second:
            scores[CLASS_SYMBOLS.index(second)] = 0.02
        return Detection(symbol, conf, (col * 80 + 30, 30, col * 80 + 50, 50), tuple(scores))

    dets = [det("K", 0.96, 4), det("K", 0.94, 3, "Q"), det("k", 0.9, 0), det("r", 0.8, 1)]
    out = one_king_per_side(dets, 640)
    assert [d.symbol for d in out] == ["K", "Q", "k", "r"]
    assert [d.corrected_from for d in out] == [None, "K", None, None]
    assert out[1].confidence == 0.94
    # A king on an already taken square (a duplicate box) or off the board is ignored.
    dup = [det("K", 0.9, 2), det("K", 0.8, 2, "Q")]
    off = [det("K", 0.9, 9), det("K", 0.8, 2, "Q")]
    assert one_king_per_side(dup, 640) == dup and one_king_per_side(off, 640) == off


def test_photo_base_anchor_projects_onto_square():
    from chessvision.board_detection import warp_board
    from chessvision.square_mapping import base_anchor, pixel_to_square, project_points
    # A board photographed at an angle: the far edge (rank 8) is narrower.
    corners = np.array([[200, 100], [600, 100], [700, 500], [100, 500]], np.float32)
    _, H = warp_board(np.zeros((600, 800, 3), np.uint8), corners, 640)
    # A tall piece standing near the camera-side edge, file d: its box rises far above its square.
    box = (340, 300, 390, 490)
    (x, y), = project_points([base_anchor(box)], H)
    (cx, cy), = project_points([((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)], H)
    assert pixel_to_square(x, y, 640) == "d1"
    assert pixel_to_square(cx, cy, 640) != "d1"     # the box centre would put it on the wrong rank


@pytest.mark.parametrize("tilt", [0.0, 0.12, 0.25])
def test_printed_border_does_not_shift_the_grid(tilt):
    """A white margin with a coloured frame line must not be taken for a row of squares."""
    import cv2
    from chessvision.board_detection import find_board_corners

    c, m = 70, 75
    n = 8 * c + 2 * m
    board = np.full((n, n, 3), 235, np.uint8)
    for r in range(8):
        for f in range(8):
            if (r + f) % 2:
                board[m + r * c:m + (r + 1) * c, m + f * c:m + (f + 1) * c] = 45
    cv2.rectangle(board, (m - 14, m - 14), (n - m + 14, n - m + 14), (60, 50, 200), 6)
    src = np.array([[0, 0], [n, 0], [n, n], [0, n]], np.float32)
    dst = np.array([[200 + tilt * 600, 90], [900 - tilt * 500, 110], [930, 650], [170, 630]], np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(board, H, (1100, 720), borderValue=(120, 140, 160))
    inner = np.array([[m, m], [n - m, m], [n - m, n - m], [m, n - m]], np.float32)
    truth = cv2.perspectiveTransform(inner.reshape(-1, 1, 2), H).reshape(4, 2)
    found = find_board_corners(photo)
    assert found is not None
    assert np.linalg.norm(found - truth, axis=1).max() < 8
