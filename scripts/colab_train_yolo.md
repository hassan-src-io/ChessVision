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

The full image zip is 24.6 GB and too slow to fetch, and Colab's free GPU time
is limited. So the work is split in two, with Google Drive in between:

1. **Fetch the photos on a CPU runtime** (no GPU time used, about 20 minutes).
   This pulls only the 2,478 photos needed (ChessReD2K plus 400 held-out test
   photos), shrinks them to 1600 px and saves one 1.45 GB tar file to Drive:

   ```bash
   from google.colab import drive; drive.mount('/content/drive')
   !mkdir -p /content/chessred /content/drive/MyDrive/chessvision && cd /content/chessred && wget -q -O annotations.json https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/3cae6364-daca-4967-b426-1e4b68cdb64c && md5sum annotations.json
   !pip -q install remotezip && cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && python ChessVision/scripts/fetch_chessred_subset.py --root /content/chessred
   !cd /content/chessred && tar cf /content/drive/MyDrive/chessvision/chessred_subset.tar annotations.json images
   ```

   (`annotations.json` should have MD5 `d34bca5ad46ec7a8df96a1d3c36784f3`.)

2. **Train on a T4 GPU runtime** (about 45 minutes for 50 epochs at 832 px,
   then about 6 minutes of evaluation). Training results go straight to Drive,
   so a cut-off session can be resumed:

   ```bash
   from google.colab import drive; drive.mount('/content/drive')
   !mkdir -p /content/chessred && tar xf /content/drive/MyDrive/chessvision/chessred_subset.tar -C /content/chessred
   !cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && pip -q install ultralytics python-chess
   !mkdir -p /content/drive/MyDrive/chessvision/runs && ln -s /content/drive/MyDrive/chessvision/runs /content/ChessVision/runs
   !cd /content/ChessVision && python scripts/convert_chessred.py --root /content/chessred --out data/chessred && python scripts/train.py --data data/chessred/data.yaml --epochs 50 --imgsz 832 --batch 16 --device 0 --model yolov8n.pt --workers 2 --name photo && python scripts/export_onnx.py --imgsz 832 --photo --out models/chessvision_yolo_photo.onnx && python scripts/evaluate_photos.py --data data/chessred --out docs/results_photo.json && zip -j photo_model.zip models/chessvision_yolo_photo.onnx models/chessvision_yolo_photo.json docs/results_photo.json && cp photo_model.zip /content/drive/MyDrive/chessvision/
   ```

   Approve the Drive prompt quickly: the mount gives up after about a minute
   (`ValueError: mount failed`); just run the cell again. If the session is
   cut off mid-training, resume with
   `from ultralytics import YOLO; YOLO('/content/drive/MyDrive/chessvision/runs/photo/weights/last.pt').train(resume=True)`.

   Download `photo_model.zip` from Drive, or in Colab with
   `from google.colab import files; files.download('/content/ChessVision/photo_model.zip')`.

3. Put `chessvision_yolo_photo.onnx` and `.json` in `models/` and
   `results_photo.json` in `docs/`. The app lists it as
   *YOLOv8 for real 3-D pieces (phone photos)*.

## B. Your own chess set (fine-tuning)

The model from section A was trained on one chess set and confuses piece types
on others. A few dozen photos of your own set teach it the difference, and no
boxes have to be drawn by hand.

1. On the laptop, `python scripts/own_photos.py prepare` writes
   `data/own/positions.html`: 12 positions to set up. Take about 5 photos of
   each and copy them all into `data/own/photos`.
2. `python scripts/own_photos.py label` works out which position each photo
   shows, makes the boxes and writes `data/own/own_yolo.zip`. Check the pictures
   in `data/own/check`. Positions 4, 8 and 12 are never trained on.
3. Upload `own_yolo.zip` to `chessvision/` in Google Drive, then on a T4
   runtime continue training from the model of section A:

   ```bash
   from google.colab import drive; drive.mount('/content/drive')
   !mkdir -p /content/chessred && tar xf /content/drive/MyDrive/chessvision/chessred_subset.tar -C /content/chessred
   !cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && pip -q install ultralytics python-chess && unzip -q -o /content/drive/MyDrive/chessvision/own_yolo.zip -d /content
   !ln -s /content/drive/MyDrive/chessvision/runs /content/ChessVision/runs
   !cd /content/ChessVision && python scripts/convert_chessred.py --root /content/chessred --out data/chessred && python scripts/own_photos.py merge --own /content/own --chessred data/chessred && python scripts/train.py --data data/mixed/data.yaml --epochs 25 --imgsz 832 --batch 16 --device 0 --model runs/photo/weights/best.pt --workers 2 --name own && python scripts/export_onnx.py --imgsz 832 --photo --out models/chessvision_yolo_photo.onnx && python scripts/evaluate_photos.py --data /content/own --images /content/own --out docs/results_own.json && python scripts/evaluate_photos.py --data data/chessred --out docs/results_photo.json && zip -j own_model.zip models/chessvision_yolo_photo.onnx models/chessvision_yolo_photo.json docs/results_own.json docs/results_photo.json && cp own_model.zip /content/drive/MyDrive/chessvision/
   ```

   If the session is cut off, set it up again (all lines but the last), run
   `from ultralytics import YOLO; YOLO('/content/ChessVision/runs/own/weights/last.pt').train(resume=True)`,
   then the last line from `export_onnx.py` on, with `--weights runs/own/weights/best.pt`.

   To add more photos later, label again, upload the new `own_yolo.zip` and continue from the last model:
   the same line with `--model runs/own/weights/best.pt --name own2` (and `--weights runs/own2/weights/best.pt`
   for `export_onnx.py`). The current model was made this way. Keep a new model only if it scores better.

   It is scored twice: on the held-out positions of your set, and on ChessReD to
   show that the old set is still read well.

## C. 2-D diagrams (synthetic boards)

```bash
!apt-get -qq install -y fonts-dejavu-core fonts-freefont-ttf fonts-noto-core fonts-symbola > /dev/null; cd /content && rm -rf ChessVision && git clone -q https://github.com/hassan-src-io/ChessVision && cd ChessVision && pip -q install ultralytics python-chess && python scripts/generate_dataset.py --out data/synth && python scripts/train.py --epochs 50 --imgsz 416 --device 0 --model yolov8n.pt --workers 2 && python scripts/export_onnx.py && python scripts/evaluate.py --detector onnx --out docs/results_yolo_colab.json
```

Then zip and download `models/chessvision_yolo.onnx` the same way and put it in
`models/`.
