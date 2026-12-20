# ChessVision: algorithms and data structures

This document explains each algorithm the team implemented, where to find it, and its complexity.

## 1. Vision pipeline

```
camera frame ──► board localisation ──► perspective warp ──► piece recognition ──► square mapping ──► FEN
                 (board_detection.py)                        (detector.py)          (square_mapping.py) (fen.py)
```

### 1.1 Board localisation (`chessvision/board_detection.py`)

Two methods run. **Square crossings** come first, because a printed border cannot fool them:

* A *crossing* is a point where two dark and two light squares meet. `find_crossings` finds saddle points
  of the brightness and keeps those whose surroundings read dark-light-dark-light on a small circle.
* `board_from_crossings` takes four neighbouring crossings as a seed and **grows a lattice** from them: it
  fits a homography, predicts the next crossings, adds those it finds nearby, and repeats.
* A 7×7 window slides over the lattice. The position where all 49 inner crossings (and the 64 squares)
  best match the checker pattern is the board. The corners are then refined to sub-pixel accuracy with
  `cornerSubPix` and a RANSAC homography.

If the crossings are not convincing (score below 0.6), the **outline method** below proposes candidates, and
the best of them are checked against the crossings too:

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
| `SquareClassifierDetector` | per-square classifier: hand-written HOG + MLP in NumPy | flat boards: scripts and tests |
| `YoloOnnxDetector` | YOLOv8n trained with Ultralytics on Colab, exported to ONNX, run with OpenCV DNN, NMS via `cv2.dnn.NMSBoxes` | flat boards: scripts and tests |
| `YoloOnnxDetector` with `input = "photo"` | YOLOv8n trained on real photos of 3-D pieces; runs on the whole photo (section 5) | **the app** |
| `UltralyticsDetector` | the same model as a `.pt` file | scripts, if `models/chessvision_yolo.pt` exists and PyTorch loads |

The app reads real pieces, so it uses only the photo model. Of the two detectors for flat boards, the classifier
scores best on the project's test set. YOLO is far more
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
* `one_king_per_side` (photos only): each side has exactly one king. One pass over the sorted detections with
  two **hash sets** (squares taken, king colours seen): a second king becomes the detector's next best class
  for that piece. O(n · 12).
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
diagrams and flat boards. Physical 3-D pieces need real photos, which is what section 5 is about.

## 5. Real photos of 3-D pieces

A standing piece rises above its square and hides the one behind it, and straightening the photo stretches
it out of shape. So the order changes: pieces are detected in the **original photo**, and only the point
where each piece stands is projected onto the board.

### 5.1 From a box to a square

* `base_anchor` takes the bottom centre of the box, raised by 20% of the box width, which is about the
  middle of the piece's base. O(1).
* `project_points` maps that point onto the 640×640 board with the homography from section 1.1. O(n).
* The usual steps follow: one piece per square, one king per side, orientation, FEN.

### 5.2 Labelling our own photos automatically (`chessvision/autolabel.py`)

Training needs a box around every piece. Instead of drawing them by hand, we set up **known positions**
(`scripts/own_photos.py prepare` prints the diagrams) and let the program work out the boxes:

1. **Which position, from which side?** `match_position` scores every known position in all four
   orientations. A piece on the right square earns points, and a wrong colour or an unexpected piece loses
   them. The photo is skipped if the best reading does not lead clearly. This is a brute-force search over
   4 × 12 readings.
2. **Where is the camera?** `BoardCamera` recovers the focal length and the camera pose from the four board
   corners, using the fact that the board's sides are perpendicular and equally long.
3. **Where must each piece appear?** A piece is modelled as a simple upright shape. Its height is measured
   from this set's own photos, and `piece_box` projects it into the photo.
4. **Tight boxes.** The detector often finds a piece but names it wrongly. `label_photo` pairs detected
   boxes with projected ones **greedily, by highest overlap (IoU) first**, and takes the *name* from the
   known position. A projected box is used only where no detection fits.

### 5.3 Training and testing

* **Transfer learning.** YOLOv8n starts from pretrained weights, learns from 1,442 ChessReD photos, and is
  then fine-tuned on those photos mixed with ours. Ours are repeated to make up 30% of the mix, so that the
  large set does not drown them out and the old set is not forgotten.
* **Honest test.** Whole positions are held out, not single photos, because two photos of one position are
  near-copies. Positions 4, 8 and 12 are never trained on.
* The scores and their limits are in the README under *Results* and *Known limitations*.
