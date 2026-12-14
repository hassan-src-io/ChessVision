# Training YOLO on Google Colab (or any machine with PyTorch)

PyTorch is blocked on the development laptop by Windows Application Control,
so YOLO training runs elsewhere and the exported ONNX model is copied back.
The app runs ONNX models with OpenCV DNN, which needs no PyTorch.

Open https://colab.research.google.com, create a notebook and set
*Runtime -> Change runtime type -> T4 GPU*.

## A. Real 3-D pieces from phone photos (ChessReD)

[ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f)
(Masouris & van Gemert, 2023; CC BY-NC-SA 4.0) has 10,800 smartphone photos of
real games. Its ChessReD2K subset has piece bounding boxes and board corners;
every photo has the true position.

1. Download, convert, train, export and evaluate in one cell (the YOLO model
   learns from ChessReD2K; evaluation uses held-out test photos):

   ```bash
   !cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && pip -q install ultralytics python-chess && mkdir -p chessred && cd chessred && wget -q -O annotations.json https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/3cae6364-daca-4967-b426-1e4b68cdb64c && wget -q -O images.zip https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/6329e969-616e-48e3-b893-a0379d1c15ba && unzip -q images.zip && cd /content/ChessVision && python scripts/convert_chessred.py --root /content/chessred --out data/chessred && python scripts/train.py --data data/chessred/data.yaml --epochs 80 --imgsz 1024 --batch 16 --device 0 --model yolov8n.pt --workers 2 --name photo && python scripts/export_onnx.py --imgsz 1024 --photo --out models/chessvision_yolo_photo.onnx && python scripts/evaluate_photos.py --data data/chessred --out docs/results_photo.json
   ```

2. Download the model:

   ```python
   !cd /content/ChessVision && zip -j photo_model.zip models/chessvision_yolo_photo.onnx models/chessvision_yolo_photo.json docs/results_photo.json
   from google.colab import files; files.download("/content/ChessVision/photo_model.zip")
   ```

3. Put `chessvision_yolo_photo.onnx` and `.json` in `models/` and
   `results_photo.json` in `docs/`. The app lists it as
   *YOLOv8 for real 3-D pieces (phone photos)*.

## B. 2-D diagrams (synthetic boards)

```bash
!apt-get -qq install -y fonts-dejavu-core fonts-freefont-ttf fonts-noto-core fonts-symbola > /dev/null; cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && cd ChessVision && pip -q install ultralytics python-chess && python scripts/generate_dataset.py --out data/synth && python scripts/train.py --epochs 50 --imgsz 416 --device 0 --model yolov8n.pt --workers 2 && python scripts/export_onnx.py && python scripts/evaluate.py --detector onnx --out docs/results_yolo_colab.json
```

Then zip and download `models/chessvision_yolo.onnx` the same way and put it in
`models/`.
