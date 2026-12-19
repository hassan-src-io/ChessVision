"""Piece detectors. All return a list of :class:`Detection` sorted by confidence.

Back-ends (``kind`` names in brackets):

* ``SquareClassifierDetector`` [mlp] - classifies each of the 64 squares with
  the NumPy MLP (works where PyTorch cannot be loaded). Default: it scores best
  on this project's evaluation set (see docs/results*.json).
* ``YoloOnnxDetector`` [onnx] - YOLOv8 exported to ONNX, run with OpenCV DNN
  (no PyTorch needed at run time).
* ``UltralyticsDetector`` [pt] - the trained ``.pt`` weights via Ultralytics.
* ``YoloOnnxDetector`` [photo] - YOLOv8 trained on real phone photos of 3-D
  pieces (ChessReD). It runs on the *whole photo* (``input == "photo"``); the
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
from .features import EMPTY_CLASS, board_features
from .sorting import merge_sort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")


@dataclass
class Detection:
    symbol: str                                  # FEN symbol, e.g. "N" or "q"
    confidence: float
    box: Tuple[float, float, float, float]       # x1, y1, x2, y2 in warped-image pixels
    scores: Optional[Tuple[float, ...]] = None   # score of every class, in CLASS_SYMBOLS order (YOLO ONNX only)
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


class BaseDetector:
    name = "base"
    input = "board"          # "board": runs on the rectified board; "photo": on the raw photo
    last_inference_ms: float = 0.0

    def detect(self, warped: np.ndarray, conf: float = 0.25) -> List[Detection]:
        raise NotImplementedError


class YoloOnnxDetector(BaseDetector):
    name = "YOLOv8 (ONNX via OpenCV DNN)"

    def __init__(self, path: str, imgsz: int = 416, input: str = "board", name: Optional[str] = None) -> None:
        self.net = cv2.dnn.readNetFromONNX(path)
        self.imgsz = imgsz
        self.input = input
        if name:
            self.name = name

    def detect(self, image: np.ndarray, conf: float = 0.25, iou: float = 0.5) -> List[Detection]:
        t0 = time.perf_counter()
        padded, scale, pad = letterbox(image, self.imgsz)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        self.net.setInput(blob)
        dets = yolo_postprocess(self.net.forward(), 0, 0, self.imgsz, conf, iou, scale=scale, pad=pad)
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


def yolo_postprocess(out: np.ndarray, w: int, h: int, imgsz: int, conf: float = 0.25,
                     iou: float = 0.5, scale: Optional[float] = None,
                     pad: Tuple[float, float] = (0.0, 0.0)) -> List[Detection]:
    """Decode a YOLOv8 output tensor of shape (1, 4 + nc, N) into detections.

    Without ``scale`` the input was stretched from ``w`` x ``h`` to ``imgsz``;
    with it, the input was letterboxed (see :func:`letterbox`).
    """
    preds = np.squeeze(out, 0).T        # (N, 4 + nc): cx, cy, w, h, class scores
    scores = preds[:, 4:]
    cls = scores.argmax(axis=1)
    confs = scores[np.arange(len(cls)), cls]
    keep = confs >= conf
    preds, cls, confs = preds[keep], cls[keep], confs[keep]
    if scale is None:
        sx, sy, ox, oy = w / imgsz, h / imgsz, 0.0, 0.0
    else:
        sx = sy = 1.0 / scale
        ox, oy = pad
    boxes = [[float((cx - bw / 2 - ox) * sx), float((cy - bh / 2 - oy) * sy), float(bw * sx), float(bh * sy)]
             for cx, cy, bw, bh in preds[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, confs.tolist(), conf, iou) if boxes else []
    dets = []
    for i in np.array(idx).ravel():
        x, y, bw, bh = boxes[i]
        dets.append(Detection(CLASS_SYMBOLS[int(cls[i])], float(confs[i]), (x, y, x + bw, y + bh),
                              tuple(map(float, preds[i, 4:]))))
    return rank_detections(dets)


class UltralyticsDetector(BaseDetector):
    name = "YOLOv8 (Ultralytics)"

    def __init__(self, path: str, imgsz: int = 416) -> None:
        from ultralytics import YOLO  # imported lazily: needs PyTorch
        self.model = YOLO(path)
        self.imgsz = imgsz

    def detect(self, warped: np.ndarray, conf: float = 0.25) -> List[Detection]:
        t0 = time.perf_counter()
        res = self.model.predict(warped, imgsz=self.imgsz, conf=conf, verbose=False)[0]
        dets = []
        for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            dets.append(Detection(CLASS_SYMBOLS[int(k)], float(c), tuple(box)))
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        return rank_detections(dets)


class SquareClassifierDetector(BaseDetector):
    name = "Square classifier (HOG + NumPy MLP)"

    def __init__(self, path: str) -> None:
        from .mlp import MLP
        self.model = MLP.load(path)

    def classify(self, warped: np.ndarray) -> np.ndarray:
        """Return a (64, 13) probability matrix, rows in image-cell order."""
        feats, _ = board_features(warped)
        return self.model.predict_proba(feats)

    def detect(self, warped: np.ndarray, conf: float = 0.25) -> List[Detection]:
        t0 = time.perf_counter()
        feats, cells = board_features(warped)
        probs = self.model.predict_proba(feats)
        dets = []
        for p, (r, c, box) in zip(probs, cells):
            k = int(p.argmax())
            if k == EMPTY_CLASS or p[k] < conf:
                continue
            dets.append(Detection(CLASS_SYMBOLS[k], float(p[k]), box))
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        return rank_detections(dets)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


DETECTOR_KINDS = {"mlp": "Square classifier (HOG + NumPy MLP)",
                  "photo": "YOLOv8 for real 3-D pieces (phone photos)",
                  "onnx": "YOLOv8 for 2-D diagrams (ONNX)",
                  "pt": "YOLOv8 (Ultralytics)"}
DEFAULT_ORDER = ["mlp", "photo", "onnx", "pt"]
MODEL_FILES = {"mlp": "square_mlp.npz", "photo": "chessvision_yolo_photo.onnx",
               "onnx": "chessvision_yolo.onnx", "pt": "chessvision_yolo.pt"}


def _sidecar(path: str) -> dict:
    """Optional JSON next to a model (e.g. {"imgsz": 640, "input": "photo"})."""
    meta = os.path.splitext(path)[0] + ".json"
    if os.path.exists(meta):
        with open(meta, encoding="utf8") as fh:
            return json.load(fh)
    return {}


def available_detectors() -> List[str]:
    """Kinds whose model file is present in ./models, in default order."""
    return [k for k in DEFAULT_ORDER
            if os.path.exists(os.path.join(MODELS, MODEL_FILES[k])) and (k != "pt" or torch_available())]


def load_detector(prefer: Optional[str] = None) -> Optional[BaseDetector]:
    """Load ``prefer`` if possible, else the first available detector (or None)."""
    order = list(DEFAULT_ORDER)
    if prefer in order:
        order.remove(prefer)
        order.insert(0, prefer)
    for kind in order:
        path = os.path.join(MODELS, MODEL_FILES[kind])
        if not os.path.exists(path):
            continue
        try:
            if kind == "onnx":
                return YoloOnnxDetector(path, name=DETECTOR_KINDS["onnx"], **_sidecar(path))
            if kind == "photo":
                meta = {"imgsz": 640, "input": "photo", **_sidecar(path)}
                return YoloOnnxDetector(path, name=DETECTOR_KINDS["photo"], **meta)
            if kind == "pt" and torch_available():
                return UltralyticsDetector(path)
            if kind == "mlp":
                return SquareClassifierDetector(path)
        except Exception:
            continue
    return None
