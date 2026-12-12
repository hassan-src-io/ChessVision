# Module 2 — Position Core & App Shell

Owner: _your name_ · Folder: `chessvision/position/`, `chessvision/ui/position_panel.py`, `chessvision/ui/theme.py`, `app.py`

Module 2 turns Module 1's detections into an 8×8 board and a validated FEN
string, and ties the whole application together.

```
list[Detection] ──► mapping.py ──► Board (8×8) ──► fen.py ──► FEN ──► validate.py ──► (ok, errors)
   (from M1)        pixel→square    2D array       RLE encoder        python-chess        (to M3)
```

## 1. Files

| File | Purpose | Key concept |
|---|---|---|
| `contracts.py` | Shared data classes for all modules | Data contract |
| `position/board.py` | 8×8 matrix, square ⇄ (row, col) | **DSA: 2D array** |
| `position/mapping.py` | Detection centre → square, rotation, conflicts | **Maths: integer division**, **DSA: hash table** |
| `position/fen.py` | Our own FEN encoder and decoder | **DSA: run-length encoding**, hash table |
| `position/validate.py` | Legal-position check with readable messages | Bit flags, library as validator |
| `position/meta.py` | Side to move, castling suggestion, en passant | Rule-based inference |
| `position/pipeline.py` | frame → FEN, timed per stage | Dependency injection, **AI: perception → symbolic state** |
| `position/evaluate.py` | Per-square and exact-board accuracy | **AI: system evaluation** |
| `ui/position_panel.py` | Board editor, metadata, FEN, validation | Streamlit session state |
| `ui/theme.py` | Colours, CSS, piece symbols | Consistent design |
| `app.py` | Loads the three panels in tabs | Integration |

## 2. Square mapping (maths)

The rectified image is 640 × 640 px, so a square is 640 / 8 = **80 px**.

```
img_col = x // 80        img_row = y // 80          (integer division)
```

Example: a box centred at (330, 250) → column 4, row 3 → **e5**.

**Rotation.** If the photo was not taken from White's side, the image grid
is turned. `rotation` is how far (clockwise) the board appears turned:

| rotation | White is… | board row r | board col c |
|---|---|---|---|
| 0 | at the bottom | `ir` | `ic` |
| 90 | on the left | `7 − ic` | `ir` |
| 180 | at the top | `7 − ir` | `7 − ic` |
| 270 | on the right | `ic` | `7 − ir` |

Tests check all 64 squares × 4 rotations (256 cases).

**Anchor point.** A tall piece leans "up" in a slanted photo, so its box
centre can fall in the square above. We read the square at
`y = top + anchor_ratio × h`. 0.5 is the centre; a larger value moves the
point toward the base of the piece. The best value was chosen with
`evaluate.py --sweep` (Section 6).

## 3. Conflicts (hash table)

Two detections can land on one square (e.g. the detector sees both a
bishop and a pawn). We keep a dictionary `square → best Detection`:

```
for det in detections:              # O(n)
    sq = pixel_to_square(det)
    if sq not in best:              # O(1) average
        best[sq] = det
    elif det.confidence > best[sq].confidence:
        record conflict; best[sq] = det
    else:
        record conflict
```

Total **O(n)** for n detections. A list-of-lists search would be O(n²).

## 4. FEN and run-length encoding

FEN lists rank 8 → rank 1, files a → h, which is exactly the order of our
2D array (row 0 = rank 8). Empty squares are **run-length encoded**: a run
of k empty squares becomes the digit k.

```
[None, None, None, None, 'wP', None, None, None]  →  "4P3"
```

The encoder walks each row once with a counter (O(64) = O(1) per board).
The decoder expands each digit back into that many empty cells and checks
every rank has exactly 8 squares. We wrote both by hand; round-trip tests
(`decode → encode` gives the same string) pass on 10 fixtures.

## 5. Validation rules

Layer 1 is our own decoder (format). Layer 2 is `python-chess`:
`chess.Board(fen).status()` returns a **bit field**; each set bit is turned
into a message with `status & FLAG`.

| Check | Example message |
|---|---|
| Format (our decoder) | "Format error: Rank 3 has 7 squares, expected 8" |
| Empty board | "The board is empty." |
| Missing king | "White king is missing." |
| Two kings of one colour | "There is more than one king of the same colour." |
| Too many pawns / pieces | "White has more than 8 pawns." |
| Pawn on rank 1 or 8 | "A pawn is on the first or eighth rank." |
| Castling rights | "Castling rights do not match the king and rook positions." |
| En passant | "The en passant square is not possible in this position." |
| Opponent in check | "The side that is NOT to move is in check…" |

python-chess is used as a **trusted validator**, not as our algorithm.

## 6. Evaluation results

Run: `python -m chessvision.position.evaluate --out docs/eval_results.md`

The evaluation photos in `tests/position/eval_set/` were captured **through the
phone webcam on its stand** (not the phone's own photo app), in the same
position and lighting as the demo, so the numbers reflect real demo conditions.

_Fill in after running on the evaluation set:_

| Metric | Value |
|---|---|
| Photos in evaluation set | _N_ |
| Per-square accuracy | _xx.x %_ |
| Exact-board accuracy | _xx.x %_ |
| Mean time: rectify / detect / map / fen+validate | _x / x / x / x ms_ |

Anchor sweep (`--sweep`):

| Anchor | Per-square | Exact-board |
|---|---|---|
| 0.5 | | |
| 0.6 | | |
| 0.7 | | |
| 0.8 | | |

Chosen `DEFAULT_ANCHOR_RATIO` = _value_, because _reason_.

**Reading the numbers:** per-square accuracy is generous (empty squares
count), so exact-board accuracy is the honest measure — one wrong square
gives a wrong FEN.

## 7. Limitations

* A single photo cannot show side to move, castling history or en passant;
  the user sets them (castling is only *suggested* from king/rook squares).
* Pieces hidden behind taller pieces cannot be detected.
* Rotation must be set by the user; it is not detected automatically.
* Accuracy depends on Module 1's detector, lighting and the phone's position;
  moving the stand or changing the light after evaluation lowers accuracy.
* Validation rejects illegal positions but cannot tell whether a legal
  position is the *right* one — hence the manual square editor.

## 8. Testing

`pytest tests/position` — about 110 tests: all 64 squares × 4 rotations,
conflicts, RLE cases, FEN round trips, every validation error type,
metadata, the pipeline with fake Module 1 functions, the evaluation script,
and the app itself through Streamlit's `AppTest`.
