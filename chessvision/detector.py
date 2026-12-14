"""Piece detectors. All return a list of :class:`Detection` sorted by confidence.

Back-ends (``kind`` names in brackets):

* ``SquareClassifierDetector`` [mlp] - classifies each of the 64 squares with
  the NumPy MLP (works where PyTorch cannot be loaded). Default: it scores best
  on this project's evaluation set (see docs/results*.json).
* ``YoloOnnxDetector`` [onnx] - YOLOv8 exported to ONNX, run with OpenCV DNN
  (no PyTorch needed at run time).
* ``UltralyticsDetector`` [pt] - the trained ``.pt`` weights via Ultralytics.
"""

from __future__ import annotations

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
    last_inference_ms: float = 0.0

    def detect(self, warped: np.ndarray, conf: float = 0.25) -> List[Detection]:
        raise NotImplementedError


class YoloOnnxDetector(BaseDetector):
    name = "YOLOv8 (ONNX via OpenCV DNN)"

    def __init__(self, path: str, imgsz: int = 416) -> None:
        self.net = cv2.dnn.readNetFromONNX(path)
        self.imgsz = imgsz

    def detect(self, warped: np.ndarray, conf: float = 0.25, iou: float = 0.5) -> List[Detection]:
        t0 = time.perf_counter()
        h, w = warped.shape[:2]
        blob = cv2.dnn.blobFromImage(warped, 1 / 255.0, (self.imgsz, self.imgsz), swapRB=True, crop=False)
        self.net.setInput(blob)
        dets = yolo_postprocess(self.net.forward(), w, h, self.imgsz, conf, iou)
        self.last_inference_ms = (time.perf_counter() - t0) * 1000
        return dets


def yolo_postprocess(out: np.ndarray, w: int, h: int, imgsz: int, conf: float = 0.25,
                     iou: float = 0.5) -> List[Detection]:
    """Decode a YOLOv8 output tensor of shape (1, 4 + nc, N) into detections."""
    preds = np.squeeze(out, 0).T        # (N, 4 + nc): cx, cy, w, h, class scores
    scores = preds[:, 4:]
    cls = scores.argmax(axis=1)
    confs = scores[np.arange(len(cls)), cls]
    keep = confs >= conf
    preds, cls, confs = preds[keep], cls[keep], confs[keep]
    sx, sy = w / imgsz, h / imgsz
    boxes = [[float((cx - bw / 2) * sx), float((cy - bh / 2) * sy), float(bw * sx), float(bh * sy)]
             for cx, cy, bw, bh in preds[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, confs.tolist(), conf, iou) if boxes else []
    dets = []
    for i in np.array(idx).ravel():
        x, y, bw, bh = boxes[i]
        dets.append(Detection(CLASS_SYMBOLS[int(cls[i])], float(confs[i]), (x, y, x + bw, y + bh)))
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
                  "onnx": "YOLOv8 (ONNX via OpenCV DNN)",
                  "pt": "YOLOv8 (Ultralytics)"}
DEFAULT_ORDER = ["mlp", "onnx", "pt"]


def available_detectors() -> List[str]:
    """Kinds whose model file is present in ./models, in default order."""
    files = {"mlp": "square_mlp.npz", "onnx": "chessvision_yolo.onnx", "pt": "chessvision_yolo.pt"}
    return [k for k in DEFAULT_ORDER
            if os.path.exists(os.path.join(MODELS, files[k])) and (k != "pt" or torch_available())]


def load_detector(prefer: Optional[str] = None) -> Optional[BaseDetector]:
    """Load ``prefer`` if possible, else the first available detector (or None)."""
    onnx = os.path.join(MODELS, "chessvision_yolo.onnx")
    pt = os.path.join(MODELS, "chessvision_yolo.pt")
    mlp = os.path.join(MODELS, "square_mlp.npz")
    order = list(DEFAULT_ORDER)
    if prefer in order:
        order.remove(prefer)
        order.insert(0, prefer)
    for kind in order:
        try:
            if kind == "onnx" and os.path.exists(onnx):
                return YoloOnnxDetector(onnx)
            if kind == "pt" and os.path.exists(pt) and torch_available():
                return UltralyticsDetector(pt)
            if kind == "mlp" and os.path.exists(mlp):
                return SquareClassifierDetector(mlp)
        except Exception:
            continue
    return None
