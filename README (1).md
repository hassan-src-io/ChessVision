# ♟ ChessVision

**Real-time chessboard recognition, FEN generation and AI move prediction.**
Point a camera at a real chessboard; ChessVision finds the board, recognises
every piece, turns the position into a FEN string, checks it is legal, and
suggests the best move — while showing classic search algorithms side by side.

DSA Lab + AI Lab project · Python · Streamlit

![Position panel](docs/assets/screenshots/position_panel.png)

---

## Features

- 📷 **Camera panel** — live webcam, automatic board detection and perspective correction, YOLO piece detection with confidence overlay.
- ♟ **Position panel** — clickable board editor, rotation setting, side-to-move/castling/en-passant controls, live FEN and legality check.
- 🧠 **Analysis panel** — BFS, DFS and Greedy Best-First search compared side by side, plus Stockfish's recommended move with an arrow.
- 📊 **Evaluation** — per-square and exact-board accuracy on labelled photos.

## Architecture

```
 webcam frame
     │
     ▼
┌──────────────────────┐   RectifiedBoard   ┌───────────────────────┐   Board + FEN   ┌────────────────────────┐
│ M1 Vision            │  + list[Detection] │ M2 Position           │ ──────────────► │ M3 Search & Engine     │
│ corners → rectify →  │ ─────────────────► │ map → 8×8 board →     │                 │ BFS / DFS / Greedy +   │
│ YOLO → merge sort    │                    │ FEN (RLE) → validate  │                 │ Stockfish (UCI)        │
└──────────────────────┘                    └───────────────────────┘                 └────────────────────────┘
            all three talk only through  chessvision/contracts.py  and share one AppState
```

## Where DSA and AI are used

| Concept | Where | Module |
|---|---|---|
| Merge sort, O(n log n) | Ranking detections by confidence — `vision/ranking.py` | M1 |
| CNN object detection (YOLO), NMS | Piece recognition — `vision/detector.py` | M1 |
| Perspective transform (homography) | Straightening the board — `vision/rectify.py` | M1 |
| 2D array | The 8×8 board — `position/board.py` | M2 |
| Hash table | Square → best detection, conflict resolution — `position/mapping.py` | M2 |
| Run-length encoding | Empty squares in FEN — `position/fen.py` | M2 |
| Perception → symbolic state, system evaluation | `position/pipeline.py`, `position/evaluate.py` | M2 |
| Stack, Queue, Min-heap (hand-written) | `ds/` | M3 |
| Graph, BFS, DFS, Greedy Best-First, visited set | `search/` | M3 |
| Heuristic function, informed vs uninformed search | `search/heuristic.py` | M3 |

## Installation

Requirements: Python 3.10 or newer, Git. Stockfish (for the Analysis panel).

```bash
git clone https://github.com/<OWNER>/ChessVision.git
cd ChessVision
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**Model weights:** download `best.pt` from <LINK TO DRIVE OR GITHUB RELEASE> and put it in `models/best.pt`.

**Stockfish:** download from https://stockfishchess.org/download/ and set the path:

```bash
# Windows (PowerShell):  $env:STOCKFISH_PATH="C:\path\to\stockfish.exe"
# macOS/Linux:           export STOCKFISH_PATH=/path/to/stockfish
```

## Camera setup (phone as a webcam)

ChessVision uses a phone as the camera. The laptop sees it as a normal webcam,
so OpenCV opens it by index, with the same code as a USB webcam.

1. **Install a phone-as-webcam app** and its laptop client, e.g. DroidCam or Iriun
   (iPhone + Mac: Continuity Camera may work). Free versions can limit resolution
   or add a watermark, so test yours first.
2. **Connect** by USB cable if the app supports it (steadier, and it charges the
   phone). Otherwise use Wi-Fi with the phone and laptop on the same network.
3. **Find the camera index.** The laptop's own webcam is usually `0`; the phone is
   often `1` or `2`:
   ```bash
   python -m chessvision.vision.camera_check
   ```
4. **Mount the phone** on a stand or clamp at a fixed height and angle, whole board
   in view, never hand held. Keep the same position for the evaluation photos and the demo.
5. **Light the board evenly**, with no glare on the pieces. Capture at **1280×720**.
6. **Browser permission:** open the app on the laptop (`localhost`), allow the camera
   when asked, and pick the phone from the device dropdown. Do not open the app from
   the phone's browser: camera access over plain `http` on another device is usually blocked.

**Backup if the phone connection fails:** switch to the laptop webcam, upload a
saved photo in the Camera tab, or use **Paste a FEN** in the Position tab.

**Demo-day checklist**
- Phone charged and plugged in; phone app and laptop client started early.
- Phone on its stand, board lit, camera index noted, browser camera permission already allowed.
- One backup photo and one backup FEN ready in case the stream drops.

## Running

```bash
streamlit run app.py            # opens http://localhost:8501
pytest                          # run all tests
python -m chessvision.position.evaluate     # end-to-end accuracy on tests/position/eval_set
```

No camera? Open the **Position** tab, expand **Paste a FEN**, and analyse any position.

## Results

| Metric | Value |
|---|---|
| Detector mAP50 (M1) | _see docs/vision.md_ |
| Per-square accuracy (end-to-end) | _see docs/position.md_ |
| Exact-board accuracy (end-to-end) | _see docs/position.md_ |
| Search comparison (visited states) | _see docs/search.md_ |

## Project structure

```
ChessVision/
├── app.py                      app shell: three panels in tabs (M2)
├── requirements.txt            dependencies for the whole team
├── chessvision/
│   ├── contracts.py            shared data contract (frozen)
│   ├── vision/                 M1: capture, corners, rectify, detector, ranking
│   ├── position/               M2: board, mapping, fen, validate, meta, pipeline, evaluate
│   ├── ds/  search/  engine/   M3: data structures, search algorithms, Stockfish
│   └── ui/                     camera_panel (M1), position_panel + theme (M2), analysis_panel (M3)
├── tests/  vision/ position/ search/
└── docs/   vision.md  position.md  search.md
```

## Team

| Member | Module | Responsibilities |
|---|---|---|
| Muhammad Hassan (572397) | M_ | |
| Muhammad Anees (550614) | M_ | |
| Kabir Ul Hasan (562491) | M_ | |

## Acknowledgements

[python-chess](https://python-chess.readthedocs.io/) (validation and move generation),
[Ultralytics YOLO](https://docs.ultralytics.com/), [OpenCV](https://opencv.org/),
[Streamlit](https://streamlit.io/), [Stockfish](https://stockfishchess.org/).
Stockfish is an external engine used through the UCI protocol; it is not our own algorithm.
