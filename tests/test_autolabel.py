import importlib.util
import os
from itertools import combinations

import cv2
import numpy as np
import pytest

from chessvision.autolabel import (BoardCamera, PIECE_SHAPE, detections_by_cell, iou, label_photo,
                                   match_position, measure_heights, pieces_by_cell, set_heights)
from chessvision.detector import Detection
from chessvision.fen import placement_to_board

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("own_photos", os.path.join(ROOT, "scripts", "own_photos.py"))
own_photos = importlib.util.module_from_spec(spec)
spec.loader.exec_module(own_photos)
BOARDS = {k: placement_to_board(p) for k, p in own_photos.positions().items()}
W, H, F = 1600, 1200, 1250.0


def true_camera(yaw_deg):
    """A camera 12 squares from the board centre, 45 degrees up. Returns a projector."""
    a, e = np.deg2rad(yaw_deg), np.deg2rad(45)
    centre = np.array([4.0, 4.0, 0.0])
    pos = centre + 12 * np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), -np.sin(e)])
    z = (centre - pos) / 12
    x = np.cross(z, [0, 0, -1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])

    def project(p):
        q = (R @ (np.atleast_2d(p) - pos).T).T
        return np.stack([F * q[:, 0] / q[:, 2] + W / 2, F * q[:, 1] / q[:, 2] + H / 2], 1)
    return project


def corners_for(project):
    return project(np.array([[0, 0, 0], [8, 0, 0], [8, 8, 0], [0, 8, 0]], float)).astype(np.float32)


@pytest.mark.parametrize("yaw", [0, 20, -35])
def test_camera_projects_points_above_the_board(yaw):
    project = true_camera(yaw)
    cam = BoardCamera(corners_for(project), W, H)
    assert cam.focal == pytest.approx(F, rel=0.02)
    tops = np.array([[0.5, 0.5, -1.8], [6.5, 3.5, -1.0], [2.5, 7.5, -1.5]])   # -z is up
    assert np.abs(cam.project(tops * [1, 1, 1]) - project(tops)).max() < 2
    assert cam.up == -1


@pytest.mark.parametrize("key,orient", [("01", 0), ("02", 180), ("06", 90), ("08", 270), ("12", 180)])
def test_labels_known_position_despite_wrong_types(key, orient):
    """Most types wrong and a quarter of the pieces missed: position, side and boxes still come out right."""
    rng = np.random.default_rng(int(key))
    cam = BoardCamera(corners_for(true_camera(15)), W, H)
    truth = {}
    for cell, s in pieces_by_cell(BOARDS[key], orient).items():
        h, base, top = PIECE_SHAPE[s.upper()]
        truth[cell] = (s, cam.piece_box(cell[1] + 0.5, cell[0] + 0.5, 0.9 * h, base, top))
    dets = []
    for s, box in truth.values():
        if rng.random() < 0.75:
            seen_as = s if rng.random() < 0.4 else ("R" if s.isupper() else "r")
            dets.append(Detection(seen_as, 0.5, tuple(np.array(box) + rng.normal(0, 2, 4))))
    seen = detections_by_cell(dets, corners_for(true_camera(15)))
    name, o, _, margin = match_position(seen, BOARDS)
    assert (name, o) == (key, orient) and margin > 2
    want = pieces_by_cell(BOARDS[name], o)
    labels = label_photo(cam, want, dets, set_heights(measure_heights(cam, want, seen)))
    assert len(labels) == len(truth)
    assert all(lb.symbol == truth[lb.cell][0] for lb in labels)
    assert np.mean([iou(lb.box, truth[lb.cell][1]) for lb in labels]) > 0.8


def test_positions_can_be_set_up_and_told_apart():
    full = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1}
    for b in BOARDS.values():
        flat = [s for row in b for s in row if s]
        assert all(flat.count(s) <= n and flat.count(s.lower()) <= n for s, n in full.items())
        assert flat.count("K") == flat.count("k") == 1
    for a, b in combinations(BOARDS.values(), 2):
        assert sum(x != y for ra, rb in zip(a, b) for x, y in zip(ra, rb)) >= 8


def test_merge_repeats_own_photos(tmp_path, monkeypatch):
    for folder, n in (("own", 2), ("red", 20)):
        for kind, ext in (("images", "jpg"), ("labels", "txt")):
            for split in ("train", "val"):
                d = tmp_path / folder / kind / split
                d.mkdir(parents=True)
                for i in range(n):
                    (d / f"{folder}{i}.{ext}").write_text("x")
    monkeypatch.setattr("sys.argv", ["x", "merge", "--own", str(tmp_path / "own"), "--chessred",
                                     str(tmp_path / "red"), "--out", str(tmp_path / "mix")])
    own_photos.main()
    lines = (tmp_path / "mix" / "train.txt").read_text().split()
    assert len(lines) == len(set(lines)) == 20 + 2 * 4
    for f in lines:
        label = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).replace(".jpg", ".txt")
        assert os.path.exists(label)
