"""Piece detector: YOLOv8 trained on real phone photos of 3-D chess pieces.

The model is trained with Ultralytics on Google Colab, exported to ONNX and run
here with OpenCV DNN, so no PyTorch is needed. It runs on the *whole photo*; the
pipeline then projects each piece's base onto the board.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .constants import CLASS_NAMES, CLASS_SYMBOLS
from .sorting import merge_sort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "chessvision_yolo_photo.onnx")


@dataclass
class Detection:
    symbol: str                                  # FEN symbol, e.g. "N" or "q"
    confidence: float
    box: Tuple[float, float, float, float]       # x1, y1, x2, y2 in pixels
    scores: Optional[Tuple[float, ...]] = None   # score of every class, in CLASS_SYMBOLS order
    corrected_from: Optional[str] = None         # symbol the detector gave, if a chess rule changed it

    @property
    def class_id(self) -> int:
        return CLASS_SYMBOLS.index(self.symbol)

    @property
    def name(self) -> str:
        return CLASS_NAMES[self.class_id]


def rank_detections(dets: Sequence[Detection]) -> List[Detection]:
    """Sort detections by confidence, highest first (custom merge sort)."""
    return merge_sort(dets, key=lambda d: d.confidence, reverse=True)


class YoloDetector:
    name = "YOLOv8 for real 3-D pieces (phone photos)"

    def __init__(self, path: str = MODEL_PATH, imgsz: int = 832) -> None:
        self.net = cv2.dnn.readNetFromONNX(path)
        self.imgsz = imgsz
        self.last_inference_ms = 0.0

    def detect(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.5) -> List[Detection]:
        t0 = time.perf_counter()
        padded, scale, pad = letterbox(image, self.imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        self.net.setInput(blob)
        dets = yolo_postprocess(self.net.forward(), conf, iou, scale, pad)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        return dets


def letterbox(image: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize keeping the aspect ratio and pad to a square (grey 114, as Ultralytics does).

    Returns the padded image, the scale factor and the (x, y) padding, so
    model coordinates map back with ``(v - pad) / scale``.
    """
    h, w = image.shape[:2]
    s = imgsz / max(h, w)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    px, py = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, left = int(round(py - 0.1)), int(round(px - 0.1))
    out = cv2.copyMakeBorder(resized, top, imgsz - nh - top, left, imgsz - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, s, (float(left), float(top))


def yolo_postprocess(out: np.ndarray, conf: float = 0.25, iou: float = 0.5, scale: float = 1.0,
                     pad: Tuple[float, float] = (0.0, 0.0)) -> List[Detection]:
    """Decode a YOLOv8 output tensor of shape (1, 4 + nc, N) into detections.

    ``scale`` and ``pad`` come from :func:`letterbox` and map model coordinates back to the photo.
    """
    preds = np.squeeze(out, 0).T        # (N, 4 + nc): cx, cy, w, h, class scores
    scores = preds[:, 4:]
    cls = scores.argmax(axis=1)
    confs = scores[np.arange(len(cls)), cls]
    keep = confs >= conf
    preds, cls, confs = preds[keep], cls[keep], confs[keep]
    ox, oy = pad
    boxes = [[float((cx - bw / 2 - ox) / scale), float((cy - bh / 2 - oy) / scale),
              float(bw / scale), float(bh / scale)] for cx, cy, bw, bh in preds[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, confs.tolist(), conf, iou) if boxes else []
    dets = []
    for i in np.array(idx).ravel():
        x, y, bw, bh = boxes[i]
        dets.append(Detection(CLASS_SYMBOLS[int(cls[i])], float(confs[i]), (x, y, x + bw, y + bh),
                              tuple(map(float, preds[i, 4:]))))
    return rank_detections(dets)


def load_detector(path: str = MODEL_PATH) -> Optional[YoloDetector]:
    """Load the model with the settings stored next to it as JSON, or return None if it is missing."""
    if not os.path.exists(path):
        return None
    settings = os.path.splitext(path)[0] + ".json"
    imgsz = 832
    if os.path.exists(settings):
        with open(settings, encoding="utf8") as fh:
            imgsz = json.load(fh).get("imgsz", imgsz)
    return YoloDetector(path, imgsz)
