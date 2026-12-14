# Training the YOLO detector on Google Colab (or any machine with PyTorch)

PyTorch is blocked on the development laptop by Windows Application Control,
so YOLO training runs elsewhere and the exported ONNX model is copied back.
The app runs ONNX models with OpenCV DNN, which needs no PyTorch.

1. Upload the project folder (without `.venv/`) to Colab or clone the repo.
2. In a Colab cell (Runtime -> GPU):

   ```bash
   pip install -r requirements.txt
   python scripts/generate_dataset.py --out data/synth --train 3000 --val 400 --test 300 --scenes 200
   python scripts/train.py --epochs 60 --imgsz 416 --device 0 --model yolov8n.pt
   python scripts/export_onnx.py
   python scripts/evaluate.py --detector onnx --out docs/results_yolo.json
   ```

   To recognise **physical 3-D pieces**, add a labelled photo dataset in YOLO
   format (12 classes, same order as `chessvision/constants.py`), point
   `--data` at its `data.yaml`, and train on that (optionally mixed with the
   synthetic set).
3. Download `models/chessvision_yolo.onnx` into the local `models/` folder.
   `load_detector()` picks the ONNX model first automatically.
