"""Export trained YOLO weights to ONNX so the app can run them with OpenCV DNN
(no PyTorch needed at inference time).

    python scripts/export_onnx.py --weights models/chessvision_yolo.pt
"""

import argparse
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(ROOT, "models", "chessvision_yolo.pt"))
    ap.add_argument("--imgsz", type=int, default=416)
    args = ap.parse_args()
    from ultralytics import YOLO

    out = YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=12, simplify=False, dynamic=False)
    dst = os.path.join(ROOT, "models", "chessvision_yolo.onnx")
    if os.path.abspath(out) != os.path.abspath(dst):  # Ultralytics may already write it there
        shutil.copy(out, dst)
    print("ONNX model written to", dst)
