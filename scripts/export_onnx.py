"""Export trained YOLO weights to ONNX so the app can run them with OpenCV DNN
(no PyTorch needed at inference time).

    python scripts/export_onnx.py --weights models/chessvision_yolo.pt
    python scripts/export_onnx.py --imgsz 1024 --photo --out models/chessvision_yolo_photo.onnx

``--photo`` marks a model that runs on whole photos of 3-D pieces; the setting
is saved next to the model as JSON, which ``load_detector`` reads.
"""

import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "chessvision_yolo.pt"))
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "chessvision_yolo.onnx"))
    ap.add_argument("--photo", action="store_true", help="model runs on whole photos (3-D pieces)")
    args = ap.parse_args()
    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=12, simplify=False, dynamic=False)
    dst = args.out
    if os.path.abspath(out) != os.path.abspath(dst):  # Ultralytics may already write it there
        shutil.copy(out, dst)
    with open(os.path.splitext(dst)[0] + ".json", "w", encoding="utf8") as fh:
        json.dump({"imgsz": args.imgsz, "input": "photo" if args.photo else "board"}, fh)
    print("ONNX model written to", dst)
