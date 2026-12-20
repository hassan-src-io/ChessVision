"""Export trained YOLO weights to ONNX so the app can run them with OpenCV DNN
(no PyTorch needed at inference time).

    python scripts/export_onnx.py --weights runs/own/weights/best.pt

The input size is saved next to the model as JSON, which ``load_detector`` reads.
"""

import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "chessvision_yolo_photo.pt"))
    ap.add_argument("--imgsz", type=int, default=832)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "chessvision_yolo_photo.onnx"))
    args = ap.parse_args()
    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=12, simplify=False, dynamic=False)
    dst = args.out
    if os.path.abspath(out) != os.path.abspath(dst):  # Ultralytics may already write it there
        shutil.copy(out, dst)
    with open(os.path.splitext(dst)[0] + ".json", "w", encoding="utf8") as fh:
        json.dump({"imgsz": args.imgsz}, fh)
    print("ONNX model written to", dst)
