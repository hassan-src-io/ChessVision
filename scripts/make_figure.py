"""Render docs/pipeline.jpg from a real photo: photo -> board and pieces -> top-down board.

    python scripts/make_figure.py tests/photos/position2.jpg
"""

import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.detector import load_detector  # noqa: E402
from chessvision.pipeline import analyze, annotate, draw_corners, draw_detections  # noqa: E402

HEIGHT = 480


def panel(img, text):
    img = cv2.resize(img, (round(img.shape[1] * HEIGHT / img.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)
    out = cv2.copyMakeBorder(img, 40, 0, 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    photo = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "tests", "photos", "position2.jpg"))
    res = analyze(photo, load_detector(), orientation=0)
    seen = draw_detections(draw_corners(photo, res.corners), res.photo_detections)
    fig = np.hstack([panel(photo, "1. phone photo"), panel(seen, "2. board and pieces found"),
                     panel(annotate(res.warped, res.detections, 0), "3. squares")])
    fig = cv2.copyMakeBorder(fig, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(fig, "4. FEN: " + res.placement, (10, fig.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (30, 30, 30), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(ROOT, "docs", "pipeline.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(res.placement)
