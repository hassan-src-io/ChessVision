# ♞ ChessVision

**Point a phone at a real chessboard and get the best move.**

DSA Lab + AI Lab project by Muhammad Hassan (572397), Muhammad Anees (550614) and Kabir Ul Hasan (562491).

![A phone photo, the pieces found in it, and the position it was turned into](docs/pipeline.jpg)

## Vision

Chess programs are very strong, but they can't see the board on your table. To get help with a real game you
have to type in the position, piece by piece. ChessVision removes that step: take one photo with a phone, and
the app reads the position and suggests a move. It needs no special board, no sensors and no fixed camera.

**Research question:** can one ordinary phone photo, taken at an angle, be turned into a correct digital chess
position, using a small model that runs on a laptop without a graphics card?

## What it does

1. **Takes a photo** from an Android phone over Wi-Fi.
2. **Finds the board** and works out its perspective (OpenCV).
3. **Recognises the 12 piece classes** on the 64 squares of the chessboard, with a YOLOv8 model we trained on real
   photos.
4. **Works out each piece's square** from where its base stands, and writes the position as FEN with our own
   encoder.
5. **Lets you correct mistakes** and say whose turn it is.
6. **Suggests the best move** with Stockfish, or with our own alpha-beta search.
7. **Compares BFS, DFS and Greedy Best-First Search** on the position from the photo.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

Then open http://localhost:8501.

### Take a photo

1. Install **IP Webcam** on an Android phone, open it and tap **Start server**.
2. Connect the phone and the computer to the same Wi-Fi network.
3. In the app, type the address the phone shows under **Phone address**, for example `192.168.1.5:8080`.
4. The **live preview** starts by itself once the phone answers, and draws the board outline it finds. Stand on White's
   side and hold the phone at about 45 degrees with the whole board in view.
5. Press **Take photo (full resolution)**.
6. Check the pieces, fix any wrong square, set **Side to move**, and press **Recommend a move**.

If the phone or the Wi-Fi is not available, open **Use a saved photo instead**. You can try it with the photos in
`tests/photos/`.

**Advanced options** holds details a photo can't show: castling rights, the en-passant square and the two move
clocks. While it is off, castling rights are assumed from where the kings and rooks stand.

### Stockfish (recommended)

Install it from https://stockfishchess.org/download/, then put the executable in `engines/`, add it to `PATH`, or
set `STOCKFISH_PATH`. Without it, the app uses our own alpha-beta search and says so.

## Where DSA and AI are used

| Part of the app | Technique | Why |
|---|---|---|
| Recognising pieces | **YOLOv8n** neural network with transfer learning | Finds and names every piece in one pass, and is small enough for a laptop |
| Choosing a move | **Minimax with alpha-beta pruning**, or Stockfish | Plans against the opponent's best replies |
| Exploring positions | **BFS, DFS, Greedy Best-First** on a graph of positions | Shows the trade-off between shortest path, memory and speed |
| Queues for the searches | Our own **queue** (circular array), **stack** (linked list) and **priority queue** (binary heap) | Each search needs a different order of exploring |
| Ranking detections and moves | Our own **merge sort** | O(n log n) and stable |
| Placing pieces on squares, skipping repeated positions | **Hash tables** | O(1) lookup |
| Labelling our training photos | **Greedy matching** by box overlap | Saved drawing about 870 boxes by hand |

[`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) explains each one with its complexity, and
[`docs/search_benchmark.md`](docs/search_benchmark.md) compares the searches.

**Main libraries:** OpenCV (board finding, running the model), NumPy, python-chess (legal moves), Streamlit (the app),
Ultralytics YOLO (training only) and pytest.

## Results

Both tests use photos the model never trained on. The whole pipeline runs: finding the board, recognising the pieces
and placing them on squares. White's side is given, as you can do in the sidebar.

| Metric | 400 public photos (ChessReD) | 16 photos of our own set |
|---|---|---|
| Squares read correctly | 99.8% | 98.4% |
| Boards with no mistake | 96.3% | 43.8% |
| Boards with at most 1 wrong square | 98.5% | 68.8% |
| Wrong squares per board, on average | 0.15 | 1.00 |
| Piece precision | 0.996 | 0.964 |
| Piece recall | 0.994 | 0.953 |

How to read them:

* **Squares read correctly** counts empty squares too, so it is always higher than the piece scores.
* **Our own set is a small, hard test.** Of its 16 photos, 11 show pieces scattered at random, and those hold 14 of
  the 16 wrong squares. The 5 photos of a normal game position hold the other 2.
* **Chess rules help.** Making sure each side has exactly one king cut the wrong squares on our own set from 22 to 16.
  The ChessReD scores were measured before we added the rule for a *missing* king.
* **White's side matters.** If the app has to guess it, 99.1% of squares are right on ChessReD but only 81.1% on our own
  set, because scattered pieces give few clues. The app says what it guessed, so you can change it.
* **The board was found in all 416 photos.**
* **Training on our own set was worth it.** Before it, 85.9% of squares were right on 11 of these 16 photos.

In a live test through the app on 20 December 2026, we set up three positions and took six photos. Five were read
perfectly. In the sixth, a rook was read as a queen; the app showed a warning, and we fixed it there.

The raw scores are in `docs/results_photo.json` (ChessReD) and `docs/results_own.json` (our own set).

### How the model was trained

We trained on Google Colab's free T4 GPU and run the exported ONNX model with
OpenCV. There were three steps at 832 px:

1. 50 epochs on 1,442 photos from ChessReD, starting from pretrained YOLOv8n weights.
2. 25 more epochs on those photos plus 31 photos of our own green-board set.
3. 25 more epochs with 41 photos of our own set.

Our photos were labelled automatically: we set up known positions, and `scripts/own_photos.py` worked out the box
around every piece. The full recipe is in [`scripts/colab_train_yolo.md`](scripts/colab_train_yolo.md).

## Known limitations

* **Chess sets.** The model learned two sets, ChessReD's and ours. Other sets will probably be read less well until a few dozen
  photos of them are added.
* **Similar pieces.** Bishops, queens, kings and rooks can be confused, above all from high above.
* **One king per side.** If a side seems to have two kings, the app keeps the one it is surer about and changes the other
  to its next best guess. If a side has none, the likeliest piece becomes the king. Both show a warning, and the guess can
  be wrong (a missing king was placed correctly in 5 of 6 test photos), so check those squares.
* **Photos from the side.** You can set White or Black at the bottom. Only the automatic guess handles other angles, so take
  the photo from White's or Black's side.
* **The board.** The whole board must be in view. If it isn't found correctly, set its corners by hand in the sidebar.
* **What a photo can't show.** Whose turn it is, castling rights, en passant and the clocks come from the user.
* **The search demos** treat both players' moves as ordinary steps, so they show that a goal *can* be reached, not that
  it can be forced. Move advice comes from Stockfish or alpha-beta.

## Future improvements

* Train on more chess sets, and on more photos of normal games.
* Find White's side more reliably, for example from the letters and numbers printed on the board.
* Follow a whole game from a video and write down the moves.
* Run on the phone itself, with no laptop.

## Project layout

```
app.py                      the app (Streamlit)
chessvision/
  camera.py                 phone camera (IP Webcam)
  board_detection.py        finds the board and straightens it
  detector.py               runs the YOLO model on the photo
  square_mapping.py         pieces -> squares, White's side, one king per side
  pipeline.py               all the steps from photo to position, and the drawings
  fen.py, validation.py     our FEN encoder/decoder, and checks that a position is legal
  datastructures.py         stack, queue and priority queue
  sorting.py                merge sort
  search.py, heuristics.py  BFS, DFS, Greedy Best-First, alpha-beta, and position scoring
  engine.py                 Stockfish, with our own search as a backup
  autolabel.py              labels photos of a known position automatically
  constants.py              the 12 piece types
models/                     the trained model (ONNX)
scripts/                    preparing photos, training, export, scoring and benchmarks
docs/                       algorithms, scores, search comparison and the picture above
tests/                      89 tests, including real photos of our board
```

Run the tests with `.venv\Scripts\python -m pytest`.

## Data and credits

* **ChessReD** by Masouris and van Gemert (2023), [4TU.ResearchData](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f),
  CC BY-NC-SA 4.0. Our model was trained on it, and this licence does not allow commercial use.
* **Ultralytics YOLOv8** for training, and **Stockfish** for move advice.
