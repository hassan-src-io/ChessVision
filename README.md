# ♞ ChessVision

**Real-time chessboard recognition, FEN generation and AI move prediction.**
DSA Lab + AI Lab project by Muhammad Hassan (572397), Muhammad Anees (550614) and Kabir Ul Hasan (562491).

ChessVision takes a camera image of a chessboard and works through these steps:

1. Finds the board and straightens it to a top-down view (OpenCV).
2. Recognises the 12 piece classes on the 64 squares.
3. Builds the 8×8 board matrix and encodes it as FEN with our own encoder.
4. Lets the user correct mistakes and fill in the metadata an image can't show.
5. Asks Stockfish over UCI for the best move, or uses a built-in alpha-beta search.
6. Demonstrates BFS, DFS and Greedy Best-First Search on the recognised position.

![pipeline](docs/pipeline.png)

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Then open http://localhost:8501. Choose **Sample scene → Generate sample** to try the app without a
real board. You can also upload a photo or screenshot, take a camera snapshot, or use the live OpenCV
webcam preview.

### Phone camera (IP Webcam)

You can use an Android phone as the camera, which usually gives a sharper, steadier top-down shot
than a laptop webcam:

1. Install **IP Webcam** on the phone, open it and tap **Start server**.
2. Connect the phone and the computer to the same Wi-Fi network.
3. In the app, choose **Live camera (webcam or phone) → Phone (IP Webcam app)** and type the address
   the phone shows, for example `192.168.1.5:8080`.
4. Use **Take photo (full resolution)** for the best recognition, or turn on **Live preview** to aim
   the phone. The preview draws the detected board outline on each frame.

To use the phone without the dashboard, run
`.venv\Scripts\python -m chessvision.camera 192.168.1.5:8080`, which opens a plain viewer window.
Press `q` to quit. Pass `0` instead of an address to use the laptop webcam.

Two trained models are included: `models/square_mlp.npz` (the default) and `models/chessvision_yolo.onnx`. To rebuild everything from scratch:

```powershell
.venv\Scripts\python scripts\generate_dataset.py --out data\synth
.venv\Scripts\python scripts\train_square_classifier.py
.venv\Scripts\python scripts\evaluate.py
.venv\Scripts\python scripts\benchmark_search.py > docs\search_benchmark.md
.venv\Scripts\python -m pytest
```

### Stockfish

Install Stockfish from https://stockfishchess.org/download/. Then do one of these:

* put the executable in `engines/`,
* add it to `PATH`, or
* set `STOCKFISH_PATH`.

Without Stockfish, the app falls back to the built-in alpha-beta search and says so in the interface.

### YOLO detector

A YOLOv8n detector was trained on Colab's free T4 GPU (50 epochs, about 30 minutes) and is included as
`models/chessvision_yolo.onnx`. The app runs it through OpenCV DNN, so no PyTorch is needed at run time.
Choose it under **Piece detector** in the sidebar. The square classifier stays the default because it
scores better on our test set (see Results).

To retrain: follow `scripts/colab_train_yolo.md`. In short, `scripts/train.py` trains with Ultralytics on
the synthetic data (or any YOLO-format dataset) and `scripts/export_onnx.py` exports to ONNX.

> **Note on this machine.** Windows Application Control blocks the PyTorch DLLs, as well as
> scikit-learn and PyAV, on the development laptop. That is why the project also ships a learned
> detector that needs only NumPy and OpenCV: hand-written HOG features plus an MLP written in NumPy,
> and why YOLO is trained on Colab.

## Project layout

```
app.py                      Streamlit dashboard
chessvision/
  board_detection.py        board localisation, perspective warp, grid fitting
  detector.py               YOLO (ONNX / Ultralytics) and square-classifier back-ends
  features.py               HOG + intensity features (HOG implemented in NumPy)
  mlp.py                    neural network in NumPy (Adam, softmax cross-entropy)
  square_mapping.py         pixel -> square mapping, orientation, hash-table board build
  fen.py                    custom FEN placement encoder/decoder + metadata
  validation.py             python-chess validation with readable messages
  datastructures.py         Stack (linked list), Queue (circular array), PriorityQueue (binary heap)
  sorting.py                merge sort (ranks detections by confidence)
  search.py                 BFS, DFS (iterative + recursive), Greedy Best-First, alpha-beta
  heuristics.py             material/position evaluation, MVV-LVA ordering
  engine.py                 Stockfish over UCI + fallback
  camera.py                 laptop webcam and phone camera (IP Webcam) sources
  synth.py                  synthetic board/scene renderer for training and testing
  pipeline.py               end-to-end image -> FEN, drawing helpers
scripts/                    dataset generation, training (MLP and YOLO), ONNX export, evaluation, benchmarks
tests/                      pytest suite (68 tests)
docs/ALGORITHMS.md          how each algorithm works and its complexity
docs/results*.json          evaluation metrics (classifier, YOLO here, YOLO on Colab)
docs/search_benchmark.md    BFS / DFS / Greedy comparison
```

## Results

Evaluated with `scripts/evaluate.py` on held-out synthetic data (separate seeds).

**Square classifier (HOG + NumPy MLP)**, the default detector:

| Metric | Rectified test boards (300) | Camera-like scenes, end to end (200) |
|---|---|---|
| Piece precision | 0.995 | 0.965 |
| Piece recall | 0.994 | 0.950 |
| Per-square accuracy | 0.998 | 0.981 |
| Exact-board accuracy | 0.913 | 0.900 |
| Piece inference time | 88.9 ms | 94.5 ms |
| Board located (corner error < 2%) | n/a | 0.955 (median error 1.14%) |
| Board localisation time | n/a | 221.5 ms |

**YOLOv8n (ONNX)**, trained on Colab. Its glyphs come from free Linux fonts (DejaVu, FreeFont,
Noto Sans Symbols 2 and others), so it was tested twice:

| Metric | Colab test set (same fonts as training) | This PC's test set (Windows fonts, never seen) |
|---|---|---|
| Piece precision, rectified / scenes | 0.999 / 0.982 | 0.838 / 0.821 |
| Piece recall, rectified / scenes | 1.000 / 0.965 | 0.832 / 0.804 |
| Per-square accuracy, rectified / scenes | 1.000 / 0.986 | 0.954 / 0.942 |
| Exact-board accuracy, rectified / scenes | 0.983 / 0.940 | 0.130 / 0.170 |

* With the fonts it was trained on, YOLO is the most accurate detector: 98% of boards exactly right,
  against 91% for the classifier. On piece styles it has never seen, it drops sharply. Its most common
  mistake is reading pawns as bishops. An earlier run trained on one font only reached 0.50 precision
  on the unseen fonts, so more drawing styles clearly help. That is also why real photos of 3-D pieces
  would need real training photos.
* The classifier's numbers are on the Windows fonts it was trained on, so the two tables are not a
  like-for-like contest.
* Auto-orientation is correct on **79%** of the test boards, which use all four orientations and include
  random piece scatters.
* Metric files: `docs/results.json` (classifier), `docs/results_yolo.json` (YOLO on this PC) and
  `docs/results_yolo_colab.json` (YOLO on Colab). The app's **Metrics** tab shows all three.
* The search comparison is in [`docs/search_benchmark.md`](docs/search_benchmark.md).
* The test suite has 68 pytest tests (`python -m pytest`).

These numbers measure synthetic 2-D boards. They are **not** a claim about photos of physical 3-D pieces (see the limitations below).

## Known limitations

* **Piece appearance.** The detector is trained on synthetic 2-D (diagram-style) pieces. It works on
  screens, printed diagrams and flat boards. Physical 3-D Staunton pieces need a labelled photo dataset;
  the YOLO training path accepts one without code changes.
* **Board localisation.** It needs the whole board in view and a visible checker pattern. Heavy
  shadows or a board edge that blends into the table can still defeat it. For those cases, use the
  manual-corner option.
* **Orientation.** Auto-orientation is a heuristic based on square colour and where the white and black
  pieces sit. For random or unusual positions, set the orientation in the sidebar.
* **Metadata.** Side to move, castling, en passant and the clocks can't be read from one image, so the
  user enters them. Castling rights are pre-filled from the king and rook positions.
* **Search demos.** The BFS, DFS and greedy searches treat both sides' moves as ordinary edges, so a
  path they find shows a goal is *reachable*, not forced. Move advice comes from Stockfish, or from
  minimax with alpha-beta when Stockfish is missing.
