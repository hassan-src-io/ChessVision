"""Train the YOLO piece detector (needs PyTorch, so it runs on Google Colab).

The defaults train YOLOv8-nano from pretrained weights on the ChessReD photos
prepared by convert_chessred.py. See scripts/colab_train_yolo.md for the full recipe.

    python scripts/train.py --epochs 50 --name photo
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "chessred", "data.yaml"))
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="photo")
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
    dst = os.path.join(ROOT, "models", "chessvision_yolo_photo.pt")
    shutil.copy(best, dst)
    print("best weights copied to", dst)


if __name__ == "__main__":
    sys.exit(main())
