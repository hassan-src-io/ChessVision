"""
chessvision/position/evaluate.py
================================
End-to-end evaluation of the WHOLE system on labelled photos.

    python -m chessvision.position.evaluate                       # default settings
    python -m chessvision.position.evaluate --anchor 0.7          # try another anchor
    python -m chessvision.position.evaluate --sweep               # compare anchors
    python -m chessvision.position.evaluate --out docs/eval_results.md

Metrics (AI evaluation)
-----------------------
* Per-square accuracy = correctly predicted squares / (64 x number of photos).
  Counts empty squares too, so it is generous: an empty board already gets
  32/64 right on the start position. Report it together with:
* Exact-board accuracy = photos where ALL 64 squares are right / photos.
  This is strict: one wrong square = a wrong FEN = a wrong engine answer.
* Time per stage (rectify, detect, map, fen+validate) in milliseconds.

A photo where no board is found scores 0 correct squares (not "64 empty").
"""
from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from chessvision.contracts import Board
from chessvision.position.fen import board_to_placement, fen_to_board
from chessvision.position.mapping import DEFAULT_ANCHOR_RATIO
from chessvision.position.pipeline import run_pipeline_detailed

DEFAULT_EVAL_DIR = Path("tests/position/eval_set")


@dataclass
class ImageResult:
    image: str
    correct_squares: int          # 0..64
    exact: bool
    true_placement: str
    pred_placement: str | None
    timings_ms: dict[str, float] = field(default_factory=dict)
    note: str = ""


@dataclass
class EvalSummary:
    anchor_ratio: float
    results: list[ImageResult]

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def per_square_accuracy(self) -> float:
        return sum(r.correct_squares for r in self.results) / (64 * self.n) if self.n else 0.0

    @property
    def exact_board_accuracy(self) -> float:
        return sum(r.exact for r in self.results) / self.n if self.n else 0.0

    def mean_timings(self) -> dict[str, float]:
        stages: dict[str, list[float]] = {}
        for r in self.results:
            for k, v in r.timings_ms.items():
                stages.setdefault(k, []).append(v)
        return {k: statistics.mean(v) for k, v in stages.items()}


def compare_boards(pred: Board, truth: Board) -> int:
    """Number of squares (0..64) where the prediction equals the truth."""
    return sum(pred[r][c] == truth[r][c] for r in range(8) for c in range(8))


def load_labels(eval_dir: Path) -> list[dict[str, str]]:
    """Rows of labels.csv: image, fen, rotation, notes (lines starting with # skipped)."""
    path = Path(eval_dir) / "labels.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [row for row in csv.DictReader(fh)
                if row.get("image") and not row["image"].startswith("#")]
    return rows


def evaluate(eval_dir: Path = DEFAULT_EVAL_DIR, anchor_ratio: float = DEFAULT_ANCHOR_RATIO,
             conf: float = 0.25, rectify_fn=None, detect_fn=None) -> EvalSummary:
    """Run the pipeline on every labelled photo and score it."""
    import cv2  # local import: only needed when we really read images

    eval_dir = Path(eval_dir)
    results: list[ImageResult] = []
    for row in load_labels(eval_dir):
        truth = fen_to_board(row["fen"])
        true_placement = board_to_placement(truth)
        frame = cv2.imread(str(eval_dir / row["image"]))
        if frame is None:
            results.append(ImageResult(row["image"], 0, False, true_placement, None,
                                       note="image file not found / unreadable"))
            continue
        out = run_pipeline_detailed(frame, rotation=int(row.get("rotation") or 0),
                                    conf=conf, anchor_ratio=anchor_ratio,
                                    rectify_fn=rectify_fn, detect_fn=detect_fn)
        if out.rectified is None or not out.rectified.found:
            results.append(ImageResult(row["image"], 0, False, true_placement, None,
                                       out.timings_ms, note="board not found"))
            continue
        correct = compare_boards(out.board, truth)
        results.append(ImageResult(row["image"], correct, correct == 64, true_placement,
                                   board_to_placement(out.board), out.timings_ms,
                                   note="; ".join(c.describe() for c in out.conflicts)))
    return EvalSummary(anchor_ratio, results)


def format_markdown(summary: EvalSummary) -> str:
    """A Markdown report you can paste into docs/position.md."""
    lines = [
        f"### Evaluation (anchor_ratio = {summary.anchor_ratio}, {summary.n} photos)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Per-square accuracy | {summary.per_square_accuracy:.1%} |",
        f"| Exact-board accuracy | {summary.exact_board_accuracy:.1%} |",
    ]
    for stage, ms in summary.mean_timings().items():
        lines.append(f"| Mean time: {stage} | {ms:.1f} ms |")
    lines += ["", "| Image | Correct squares | Exact | Note |", "|---|---|---|---|"]
    for r in summary.results:
        lines.append(f"| {r.image} | {r.correct_squares}/64 | {'✓' if r.exact else '✗'} | {r.note} |")
    return "\n".join(lines)


def sweep(eval_dir: Path, ratios=(0.5, 0.6, 0.7, 0.8), **kwargs) -> list[EvalSummary]:
    """Try several anchor ratios (Day 6 'lower-in-the-box' experiment)."""
    return [evaluate(eval_dir, anchor_ratio=a, **kwargs) for a in ratios]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ChessVision end-to-end evaluation")
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--anchor", type=float, default=DEFAULT_ANCHOR_RATIO)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--sweep", action="store_true", help="compare anchor ratios 0.5-0.8")
    parser.add_argument("--out", type=Path, help="also write the Markdown report to this file")
    args = parser.parse_args(argv)

    if args.sweep:
        summaries = sweep(args.eval_dir, conf=args.conf)
        report = "\n".join(["| Anchor | Per-square | Exact-board |", "|---|---|---|"] + [
            f"| {s.anchor_ratio} | {s.per_square_accuracy:.1%} | {s.exact_board_accuracy:.1%} |"
            for s in summaries])
    else:
        report = format_markdown(evaluate(args.eval_dir, args.anchor, args.conf))

    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
