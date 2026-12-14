"""Render docs/pipeline.png: input scene -> detected outline -> rectified, labelled board."""

import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chessvision.detector import load_detector  # noqa: E402
from chessvision.pipeline import analyze, annotate, draw_corners  # noqa: E402
from chessvision.synth import random_position, render_board, render_scene  # noqa: E402


def label(img, text):
    out = cv2.copyMakeBorder(img, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
    rb = render_board(random_position(rng), 640, 0, rng)
    scene = render_scene(rb, rng).image
    res = analyze(scene, load_detector(), orientation=0)
    h = 480
    a = cv2.resize(scene, (int(scene.shape[1] * h / scene.shape[0]), h))
    b = cv2.resize(draw_corners(scene, res.corners), a.shape[1::-1])
    c = cv2.resize(annotate(res.warped, res.detections, 0), (h, h))
    panels = [label(a, "1. camera image"), label(b, "2. board localised"), label(c, "3. rectified + pieces")]
    gap = np.full((h + 40, 12, 3), 255, np.uint8)
    fig = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    fig = cv2.copyMakeBorder(fig, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(fig, "FEN: " + res.placement + ("   (matches ground truth)" if res.placement == rb.fen else
                                                 "   (truth: " + rb.fen + ")"),
                (10, fig.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    cv2.imwrite(os.path.join(ROOT, "docs", "pipeline.png"), fig)
    print(res.placement, rb.fen == res.placement)
