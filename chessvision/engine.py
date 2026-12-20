"""Stockfish integration over UCI, with a built-in alpha-beta fallback."""

from __future__ import annotations

import glob
import os
import shutil
from dataclasses import dataclass, field
from typing import List, Optional

import chess
import chess.engine

from .search import alphabeta_best_move

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_stockfish() -> Optional[str]:
    """Locate a Stockfish binary: $STOCKFISH_PATH, PATH, then ./engines/."""
    env = os.environ.get("STOCKFISH_PATH")
    if env and os.path.isfile(env):
        return env
    for name in ("stockfish", "stockfish.exe"):
        found = shutil.which(name)
        if found:
            return found
    for pattern in ("engines/**/stockfish*.exe", "engines/**/stockfish*"):
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            if os.path.isfile(path) and (path.endswith(".exe") or os.access(path, os.X_OK)):
                return path
    return None


@dataclass
class EngineMove:
    source: str                 # "stockfish" or "alpha-beta"
    san: Optional[str]
    uci: Optional[str]
    score: str                  # human readable, from side to move
    depth: int
    pv: List[str] = field(default_factory=list)
    nodes: int = 0
    note: str = ""


def _format_score(score: chess.engine.PovScore, turn: bool) -> str:
    s = score.pov(turn)
    if s.is_mate():
        return f"mate in {s.mate()}"
    cp = s.score()
    return f"{cp / 100:+.2f}"


def stockfish_move(fen: str, path: Optional[str] = None, think_time: float = 0.5,
                   depth: Optional[int] = None, skill: int = 20) -> EngineMove:
    path = path or find_stockfish()
    if not path:
        raise FileNotFoundError("Stockfish binary not found")
    board = chess.Board(fen)
    limit = chess.engine.Limit(time=think_time, depth=depth)
    with chess.engine.SimpleEngine.popen_uci(path) as eng:
        try:
            eng.configure({"Skill Level": skill})
        except chess.engine.EngineError:
            pass
        info = eng.analyse(board, limit)
    pv_moves = info.get("pv", [])
    pv, b = [], board.copy()
    for mv in pv_moves:
        pv.append(b.san(mv))
        b.push(mv)
    best = pv_moves[0] if pv_moves else None
    return EngineMove("stockfish", pv[0] if pv else None, best.uci() if best else None,
                      _format_score(info["score"], board.turn) if "score" in info else "?",
                      int(info.get("depth", 0)), pv, int(info.get("nodes", 0)),
                      "Best move found under the selected engine settings.")


def recommend_move(fen: str, think_time: float = 0.5, fallback_depth: int = 3,
                   prefer_stockfish: bool = True) -> EngineMove:
    """Stockfish if available, otherwise the built-in alpha-beta search."""
    if prefer_stockfish and find_stockfish():
        try:
            return stockfish_move(fen, think_time=think_time)
        except Exception as exc:  # engine crashed or bad binary -> fall back
            note = f"Stockfish failed ({exc}); used built-in search."
        else:  # pragma: no cover
            note = ""
    elif not prefer_stockfish:
        note = "Stockfish is switched off; used the built-in alpha-beta search."
    else:
        note = "Stockfish not found; used the built-in alpha-beta search."
    r = alphabeta_best_move(fen, depth=fallback_depth)
    return EngineMove("alpha-beta", r.move, r.uci, f"{r.score / 100:+.2f}", r.depth, r.pv, r.nodes, note)
