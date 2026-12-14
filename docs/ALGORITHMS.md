# ChessVision: algorithms and data structures

This document explains each algorithm the team implemented, where to find it, and its complexity.

## 1. Vision pipeline

```
camera frame ──► board localisation ──► perspective warp ──► piece recognition ──► square mapping ──► FEN
                 (board_detection.py)                        (detector.py)          (square_mapping.py) (fen.py)
```

### 1.1 Board localisation (`chessvision/board_detection.py`)

1. **Candidate generation.** Several binary maps are built from the grey image: Canny edges at two
   threshold settings, adaptive threshold, Otsu (and its inverse), and a *texture blob*. For the blob,
   the edge map is morphologically **closed** to fill the squares and then **opened** to delete thin
   clutter such as cables or table edges. Large contours from each map become candidates:
   * `approxPolyDP` of the contour and of its convex hull, and
   * `quad_from_longest_sides`, which keeps the 4 longest sides of the simplified hull and intersects
     neighbouring sides. This recovers a corner that was clipped or hidden.
2. **Grid scoring.** Each candidate is warped, with a 10% margin around it, into a 320×320 square.
   Gradient-projection profiles are computed: the 60th percentile of |∂I/∂x| per column and of
   |∂I/∂y| per row. An exhaustive search over *(start, spacing)* finds the 9 equally spaced lines
   that best match each profile. Score = (mean + min of the profile on those lines) / mean of the
   profile. This means:
   * the grid can **shrink** inside a frame or **grow** past a clipped candidate, and
   * one strong edge can't fake a grid, because the weakest line counts.
3. **Checkerboard consistency.** The fitted grid is warped again. Each cell's brightness is read from
   its four corner patches (pieces sit in the middle). The score is multiplied by how well the cells
   alternate light and dark. The best candidate wins, and the fit is iterated twice.
4. **Perspective correction.** `cv2.getPerspectiveTransform` gives a homography *H* from the 4 corners
   to a 640×640 top-down image.

Complexity: candidate count *k* ≤ 25. Each grid fit costs O(S²) for the warp plus O(S·W) for the
(start, spacing) search, where S = 320 and W ≈ 70 spacing steps. Measured time is about 170 ms per
frame on the laptop CPU.

### 1.2 Piece recognition (`chessvision/detector.py`)

| Back-end | Model | When it is used |
|---|---|---|
| `SquareClassifierDetector` | per-square classifier: hand-written HOG + MLP in NumPy | default |
| `YoloOnnxDetector` | YOLOv8n trained with Ultralytics on Colab, exported to ONNX, run with OpenCV DNN, NMS via `cv2.dnn.NMSBoxes` | chosen in the sidebar |
| `UltralyticsDetector` | the same model as a `.pt` file | chosen in the sidebar, if `models/chessvision_yolo.pt` exists and PyTorch loads |

The classifier is the default because it scores best on the project's test set. YOLO is far more
accurate on the glyph fonts it was trained on, but generalises poorly to unseen ones (see the README).

**Square classifier.** The rectified board is cut into 64 cells. Each cell is described by 1061 features:

* **HOG** (Dalal & Triggs, in `features.hog`): 48×48 cell, 8×8-pixel cells, 9 unsigned orientation
  bins with linear vote interpolation, and 2×2 blocks with L2-Hys normalisation. That makes
  25 blocks × 36 = 900 values.
* Intensity histogram and statistics **relative to the square's own background**, taken from the
  median of its border ring. This separates white pieces from black pieces regardless of square colour.
* A 12×12 background-relative thumbnail.

The **MLP** (`chessvision/mlp.py`) has layers 1061 → 256 → 128 → 13 with ReLU and softmax
cross-entropy. It is trained with He initialisation, mini-batch Adam, cosine learning-rate decay,
L2 weight decay and square-root class weighting. Class 12 is *empty*. All of this is written in NumPy,
so the AI component also works where PyTorch can't run.

**Ranking.** Detections are sorted by confidence with our own **merge sort** (`sorting.py`), which is
stable and O(n log n).

### 1.3 Square mapping (`chessvision/square_mapping.py`)

* `pixel_to_cell`: (x, y) → ⌊y/(S/8)⌋, ⌊x/(S/8)⌋. O(1).
* `cell_to_matrix`: applies the board orientation (0/90/180/270°) as an index rotation. O(1). Tests
  check that it is a bijection and that it agrees with `matrix_to_cell`.
* `build_board`: walks the confidence-sorted detections. A **hash table** (`dict`) keyed by square name
  keeps the first, most confident, piece per square and records the rest as conflicts. O(n).
* `guess_orientation` uses two cues:
  1. **Square colour.** h1 is always a light square. `light_square_parity` compares the median
     brightness of the two checkerboard colour classes, which picks between {0°, 180°} and {90°, 270°}.
  2. **Piece distribution.** A confidence-weighted count of white minus black pieces in each half of
     the image picks the side White is playing from.

### 1.4 FEN encoding (`chessvision/fen.py`)

`board_to_placement` visits the 8×8 matrix rank by rank (row 0 = rank 8). It writes each piece symbol
and run-length encodes consecutive empty squares as a digit. Time is O(64). `placement_to_board`
inverts it and validates every field. Metadata that one image can't show is supplied by the user:
side to move, castling, en passant, and the two clocks (`PositionMeta`). `plausible_castling` pre-fills
castling rights from the king and rook positions. `validation.py` turns python-chess status flags
into readable messages.

## 2. Data structures (`chessvision/datastructures.py`)

| Structure | Implementation | Operations |
|---|---|---|
| `Stack` | singly linked list | push / pop / peek O(1) |
| `Queue` | growable circular array (doubles when full) | enqueue / dequeue amortised O(1) |
| `PriorityQueue` | binary min-heap in an array; ties broken FIFO by a sequence number | push / pop O(log n), peek O(1) |

## 3. Search algorithms (`chessvision/search.py`)

The **graph** has positions as vertices and legal moves as edges. A state's key is the FEN without
the clocks (placement, turn, castling, en passant). A **hash table** of visited keys stops a position
reached by a transposition from being expanded twice. Every search is depth-limited and node-limited.

Goals:

* **mate**: the side to move at the root delivers checkmate.
* **material**: the root side's material balance improves by at least *t* centipawns.

| Algorithm | Frontier | Finds | Time | Memory |
|---|---|---|---|---|
| BFS | `Queue` (FIFO); goal tested when a state is generated | shortest path in plies | O(b^d) | O(b^d) |
| DFS (iterative) | `Stack` (LIFO); remembers the shallowest depth per state so that depth-limited DFS stays complete | some path | O(b^d) | O(b·d) |
| DFS (recursive) | the call stack | some path | O(b^d) | O(d) |
| Greedy best-first | `PriorityQueue` keyed by −h(state) | some path, often fast | O(b^d) worst case, O(log n) per heap operation | O(b^d) |

*b* ≈ 35 legal moves on average and *d* is the depth limit.

The **heuristic** h (in `heuristics.py`) is the material balance (P = 100, N = 320, B = 330,
R = 500, Q = 900) plus small centre and mobility bonuses. Checkmate scores ±100 000.

Because both sides' moves are treated as ordinary edges, a path found by these searches proves the goal
is *reachable*, not *forced*. For real move advice the app uses:

* **Stockfish** over UCI (`engine.py`). Its result is reported as "the best move found under the
  selected engine settings".
* **`alphabeta_best_move`** as a fallback when Stockfish isn't installed. It is negamax with alpha-beta
  pruning, a captures-only quiescence search, and MVV-LVA move ordering sorted with our merge sort.

`scripts/benchmark_search.py` compares the four searches by states visited, states generated, peak
frontier size and runtime. The results are in `docs/search_benchmark.md`.

## 4. Synthetic data (`chessvision/synth.py`)

Training data is rendered, so labels are exact and unlimited:

* **Positions.** 55% come from random legal games (captures favoured, so material thins out
  realistically). 45% are random scatters with both kings.
* **Pieces.** Pieces are chess glyphs from the installed fonts that really draw them (two on Windows;
  DejaVu, FreeFont, Noto Sans Symbols 2 and others on Linux/Colab), in three styles: filled ivory with a dark
  stroke, diagram outline, and filled black. The label is the glyph's *ink* bounding box.
* **Boards.** Eight colour palettes with jitter, optional grid lines and coordinate labels, and all four
  orientations, with the light/dark pattern following real chess squares.
* **Augmentation.** Corner jitter (an imperfect warp), resolution loss, brightness and contrast changes,
  colour cast, a lighting gradient, a soft shadow, blur, Gaussian noise and JPEG artefacts.
* **Scenes.** A board, optionally framed, is placed on a cluttered background with rotation and
  perspective tilt. The board stays fully in view. These scenes test the whole pipeline.

**Known limitation.** The renderer produces 2-D diagram-style pieces, which matches screens, printed
diagrams and flat boards. Physical 3-D pieces need a labelled photo dataset. The YOLO training script
accepts any YOLO-format dataset for this (see `scripts/colab_train_yolo.md`).
