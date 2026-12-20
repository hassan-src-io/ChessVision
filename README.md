# ♞ ChessVision

**Real-time chessboard recognition, FEN generation and AI move prediction.**
DSA Lab + AI Lab project by Muhammad Hassan (572397), Muhammad Anees (550614) and Kabir Ul Hasan (562491).

ChessVision takes a camera image of a chessboard and works through these steps:

1. Finds the board and straightens it to a top-down view (OpenCV).
2. Recognises the 12 piece classes on the 64 squares of the chessboard.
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

Then open http://localhost:8501 and connect a phone as the camera.

### Phone camera (IP Webcam)

The app reads a real board through an Android phone:

1. Install **IP Webcam** on the phone, open it and tap **Start server**.
2. Connect the phone and the computer to the same Wi-Fi network.
3. In the app, type the address the phone shows under **Phone address**, for example `192.168.1.5:8080`.
4. Hold the phone at about 45 degrees with the whole board in view, then press **Take photo (full
   resolution)**. You can turn on **Live preview** first to aim the phone; it draws the detected board
   outline on each frame.
5. Check the pieces, set **Side to move**, and press **Recommend a move**.

If the phone or the Wi-Fi is not available, open **Use a saved photo instead** and choose a picture of the board.

**Advanced options** holds the details a photo can't show: the FEN piece placement, castling rights,
en-passant square and the two clocks. While it is off, castling rights are assumed from where the kings
and rooks stand.

To see the phone's picture without the dashboard, run
`.venv\Scripts\python -m chessvision.camera 192.168.1.5:8080`, which opens a plain viewer window.
Press `q` to quit.

### Models and tests

The app uses one model, `models/chessvision_yolo_photo.onnx`, which reads real pieces. Two earlier models for
flat, drawn boards are kept for the scripts and tests: `models/square_mlp.npz` and
`models/chessvision_yolo.onnx`. To rebuild those two from scratch and run the tests:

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

The app's detector is a YOLOv8n, `models/chessvision_yolo_photo.onnx`. It reads **real 3-D pieces in phone
photos**, was trained on real photos from the ChessReD dataset and of our own set, and runs on the whole photo.
OpenCV DNN runs it, so no PyTorch is needed at run time.

An earlier YOLOv8n, `models/chessvision_yolo.onnx`, was trained on drawn boards (50 epochs on Colab's free
T4 GPU, about 30 minutes). The app no longer offers it.

To retrain: follow `scripts/colab_train_yolo.md`. In short, `scripts/train.py` trains with Ultralytics on
the synthetic data (or any YOLO-format dataset) and `scripts/export_onnx.py` exports to ONNX.

> **Note on this machine.** Windows Application Control blocks the PyTorch DLLs, as well as
> scikit-learn and PyAV, on the development laptop. That is why the project also has a learned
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
  camera.py                 phone camera (IP Webcam) source
  autolabel.py              labels photos of a known position automatically
  synth.py                  synthetic board/scene renderer for training and testing
  pipeline.py               end-to-end image -> FEN, drawing helpers
scripts/                    dataset generation, training (MLP and YOLO), ONNX export, evaluation, benchmarks,
                            labelling photos of your own set (own_photos.py)
tests/                      pytest suite (91 tests)
docs/ALGORITHMS.md          how each algorithm works and its complexity
docs/results*.json          evaluation metrics (classifier, YOLO here, YOLO on Colab, YOLO on real photos)
docs/search_benchmark.md    BFS / DFS / Greedy comparison
```

## Results

### Report card: the app's detector

**YOLOv8n for real 3-D pieces** (`models/chessvision_yolo_photo.onnx`), trained on Colab's T4 in three
steps: 50 epochs at 832 px on the 1,442 ChessReD2K training photos, then twice 25 more epochs on those photos
plus photos of our own green-board set (first 31, then 41; repeated so they make up 30% of each epoch). Our photos were
labelled automatically by `scripts/own_photos.py`, with no boxes drawn by hand.

Tested end to end with `scripts/evaluate_photos.py` on photos never used for training: the board is found
automatically, pieces are detected in the raw photo, and each piece's base is projected onto the board.

| Metric (orientation given) | 400 ChessReD photos | 16 photos of our own set |
|---|---|---|
| Piece precision | 0.996 | 0.952 |
| Piece recall | 0.994 | 0.941 |
| Per-square accuracy | 0.998 | 0.980 |
| Exact-board accuracy | 0.963 | 0.375 |
| Boards with at most 1 wrong square | 0.985 | 0.625 |
| Mean wrong squares per board | 0.15 | 1.25 |

* Before any training on our own set, per-square accuracy on 11 of these 16 photos was 0.859. The third step
  made a small difference on the 16 photos (20 wrong squares instead of 21), most of it on the normal game
  position (2 instead of 4).
* If a side has two kings, the app keeps the more confident one and changes the other to the detector's next
  best guess, with a warning. On our own set this leaves 20 wrong squares instead of 22. It changes nothing
  on the ChessReD photos. It can pick the wrong king, so check both squares when the warning appears.
* Per-square accuracy counts empty squares too, so it is always higher than the piece scores.
* The 16 photos show 3 positions: one from a normal game (5 photos, 2 wrong squares) and two with pieces
  scattered at random (11 photos, 18 wrong squares). It is a small test. Photos taken from high above are the
  hardest, so hold the phone at about 45 degrees.
* When the orientation is found automatically, per-square accuracy is 0.991 on ChessReD but only 0.808 on
  our own set: the scattered positions give few clues about which side is White's. Set the orientation in
  the sidebar.
* The board was found in all 416 photos. A full photo took about 1 s on Colab's CPU.
* Metric files: `docs/results_photo.json` and `docs/results_own.json`.
  Recipe: `scripts/colab_train_yolo.md`.

### Earlier detectors for flat, drawn boards

Evaluated with `scripts/evaluate.py` on held-out synthetic data (separate seeds).

**Square classifier (HOG + NumPy MLP)**:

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
  `docs/results_yolo_colab.json` (YOLO on Colab).
* The search comparison is in [`docs/search_benchmark.md`](docs/search_benchmark.md).
* The test suite has 91 pytest tests (`python -m pytest`).

## Known limitations

* **Piece appearance.** The app reads real 3-D pieces, not screenshots or printed diagrams. Its model was trained on two chess sets (ChessReD and our own), so other
  sets may need extra photos; `scripts/own_photos.py` labels them automatically.
* **Board localisation.** It needs the whole board in view and a visible checker pattern. Heavy
  shadows or a board edge that blends into the table can still defeat it. For those cases, use the
  manual-corner option.
* **Orientation.** Auto-orientation is a heuristic based on square colour and where the white and black
  pieces sit. For random or unusual positions, set the orientation in the sidebar.
* **Metadata.** Side to move, castling, en passant and the clocks can't be read from one image, so the
  user enters them (all but the side to move are under **Advanced options**). Castling rights are pre-filled from the king and rook positions.
* **Search demos.** The BFS, DFS and greedy searches treat both sides' moves as ordinary edges, so a
  path they find shows a goal is *reachable*, not forced. Move advice comes from Stockfish, or from
  minimax with alpha-beta when Stockfish is missing.
