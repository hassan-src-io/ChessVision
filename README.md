# Evaluation set (owner: M2, photos by all three)

Photos of real board positions whose correct FEN we know. `evaluate.py`
runs the whole pipeline on each photo and compares the result with the label.

## How to add a photo

1. Set up a position on the real board (from a game, a puzzle, or random but legal).
2. Get its FEN: set it up on https://lichess.org/editor and copy the FEN,
   or write it by hand.
3. Take the photo. Save it here as `pos_01.jpg`, `pos_02.jpg`, ...
   (JPEG, about 1 MB or less, longest side about 1280 px).
4. Add one line to `labels.csv`:

```
image,fen,rotation,notes
pos_01.jpg,rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1,0,daylight front view
pos_02.jpg,r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w - - 1 6,180,photo from Black's side
```

* `rotation` is 0 when White is at the bottom of the photo, 180 when Black is,
  90 when White is on the left, 270 when White is on the right.
* Only the placement part of the FEN (before the first space) is scored.
* Vary lighting, angle and position type. Aim for 15-20 photos.
