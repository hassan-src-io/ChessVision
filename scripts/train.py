"""Train the YOLO piece detector.

Defaults train a YOLOv8-nano model from scratch (no pretrained download needed)
on the synthetic dataset. Pass --data to use any YOLO-format dataset, e.g. a
labelled set of photos of a physical board, and --model yolov8n.pt to start
from COCO-pretrained weights (downloaded by Ultralytics).

    python scripts/train.py --epochs 40 --imgsz 416
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "synth", "data.yaml"))
    ap.add_argument("--model", default="yolov8n.yaml")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="chessvision")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, project=os.path.join(ROOT, "runs"),
        name=args.name, exist_ok=True, plots=False, patience=15, seed=0,
        degrees=0.0, fliplr=0.0, mosaic=1.0, close_mosaic=8, hsv_s=0.4, hsv_v=0.3,
        cos_lr=True,
    )
    best = os.path.join(ROOT, "runs", args.name, "weights", "best.pt")
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    dst = os.path.join(ROOT, "models", "chessvision_yolo.pt")
    shutil.copy(best, dst)
    print("best weights copied to", dst)


if __name__ == "__main__":
    sys.exit(main())
