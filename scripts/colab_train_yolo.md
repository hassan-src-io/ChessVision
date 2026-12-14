# Training the YOLO detector on Google Colab (or any machine with PyTorch)

PyTorch is blocked on the development laptop by Windows Application Control,
so YOLO training runs elsewhere and the exported ONNX model is copied back.
The app runs ONNX models with OpenCV DNN, which needs no PyTorch.

1. Open https://colab.research.google.com, create a notebook and set
   *Runtime -> Change runtime type -> T4 GPU*.
2. Run this single cell. It clones the repo, renders the synthetic dataset
   (DejaVu Sans supplies the chess glyphs on Linux), trains YOLOv8n from
   COCO-pretrained weights for 50 epochs (about 25 minutes on a T4), exports
   ONNX and evaluates it:

   ```bash
   !apt-get -qq install -y fonts-dejavu-core > /dev/null; cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && cd ChessVision && pip -q install ultralytics python-chess && python scripts/generate_dataset.py --out data/synth && python scripts/train.py --epochs 50 --imgsz 416 --device 0 --model yolov8n.pt --workers 2 && python scripts/export_onnx.py && python scripts/evaluate.py --detector onnx --out docs/results_yolo.json
   ```

   Then download the model with a second cell:

   ```python
   !cd /content/ChessVision && zip -j yolo_model.zip models/chessvision_yolo.onnx docs/results_yolo.json
   from google.colab import files; files.download("/content/ChessVision/yolo_model.zip")
   ```

   To recognise **physical 3-D pieces**, add a labelled photo dataset in YOLO
   format (12 classes, same order as `chessvision/constants.py`), point
   `--data` at its `data.yaml`, and train on that (optionally mixed with the
   synthetic set).
3. Unzip `chessvision_yolo.onnx` into the local `models/` folder.
   `load_detector()` picks the ONNX model first automatically.
