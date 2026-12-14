"""Compare BFS, DFS and Greedy Best-First on a few positions.

    python scripts/benchmark_search.py > docs/search_benchmark.md
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chessvision.search import compare  # noqa: E402

CASES = [
    ("Back-rank mate in 1", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "mate", 0, 3),
    ("Scholar's mate in 1", "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 2 3", "mate", 0, 3),
    ("Knight fork (win rook)", "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1", "material", 500, 3),
    ("Win material (opening)", "rnbqkbnr/ppp2ppp/8/3pp3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3", "material", 100, 3),
]


def main() -> None:
    print("| Position | Goal | Algorithm | Found | Plies | Path | Visited | Generated | Max frontier | Time (ms) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for title, fen, goal, thr, depth in CASES:
        g = "mate" if goal == "mate" else f"+{thr} cp"
        for r in compare(fen, goal, thr, depth, max_nodes=30_000):
            row = r.as_row()
            print(f"| {title} | {g} (depth {depth}) | {row['algorithm']} | {row['found']} | {row['plies']} | "
                  f"{row['path']} | {row['visited']} | {row['generated']} | {row['max_frontier']} | "
                  f"{row['time_ms']} |")


if __name__ == "__main__":
    main()
