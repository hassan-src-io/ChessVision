"""Educational state-space search over chess positions.

States (graph vertices) are positions; edges are legal moves. Each algorithm
explores a *depth-limited* tree from the recognised position looking for a
goal state and reports how much work it did, so their behaviour can be
compared:

* BFS - FIFO :class:`Queue`; finds the shortest move sequence (in plies).
* DFS - LIFO :class:`Stack` (iterative) or recursion; memory-light, finds
  *a* sequence, not necessarily the shortest.
* Greedy Best-First - binary-heap :class:`PriorityQueue` ordered by the
  material/position heuristic; expands the most promising state first.

A hash table (``dict``) of visited states prevents re-expanding positions
reached by transposition.

Goals
-----
* ``"mate"``: the side to move at the root delivers checkmate.
* ``"material"``: the root side's material balance improves by at least
  ``threshold`` centipawns (e.g. 300 = win a minor piece).

Both sides' moves are explored as ordinary edges, so a found path means the
goal is *reachable* within the depth limit, not that it can be forced
against best defence (that needs minimax - see :func:`alphabeta_best_move`).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import chess

from .datastructures import PriorityQueue, Queue, Stack
from .heuristics import MATE_SCORE, evaluate, material_balance, mvv_lva
from .sorting import merge_sort


def state_key(board: chess.Board) -> str:
    """Hashable identity of a position (placement, turn, castling, en passant)."""
    return " ".join(board.fen(en_passant="legal").split()[:4])


@dataclass
class SearchResult:
    algorithm: str
    found: bool
    path: List[str] = field(default_factory=list)  # SAN moves from the root
    visited: int = 0          # states expanded (successors generated)
    generated: int = 0        # successor states created
    max_frontier: int = 0     # peak size of the queue/stack/heap
    elapsed_ms: float = 0.0
    depth_limit: int = 0
    truncated: bool = False   # hit max_nodes before finishing

    def as_row(self) -> dict:
        return {
            "algorithm": self.algorithm, "found": self.found, "plies": len(self.path),
            "path": " ".join(self.path) or "-", "visited": self.visited,
            "generated": self.generated, "max_frontier": self.max_frontier,
            "time_ms": round(self.elapsed_ms, 1), "truncated": self.truncated,
        }


class Problem:
    def __init__(self, fen: str, goal: str = "mate", threshold: int = 300,
                 depth: int = 3, max_nodes: int = 50_000) -> None:
        self.root = chess.Board(fen)
        self.side = self.root.turn
        self.goal = goal
        self.threshold = threshold
        self.depth = depth
        self.max_nodes = max_nodes
        self._base = material_balance(self.root, self.side)

    def is_goal(self, board: chess.Board) -> bool:
        if self.goal == "mate":
            return board.is_checkmate() and board.turn != self.side
        if self.goal == "material":
            return material_balance(board, self.side) - self._base >= self.threshold
        raise ValueError(f"unknown goal {self.goal!r}")

    def heuristic(self, board: chess.Board) -> float:
        """Higher = more promising for the root side."""
        return float(evaluate(board, self.side))

    def to_san(self, moves: Tuple[str, ...]) -> List[str]:
        b = self.root.copy()
        out = []
        for uci in moves:
            mv = chess.Move.from_uci(uci)
            out.append(b.san(mv))
            b.push(mv)
        return out


def _replay(root: chess.Board, moves: Tuple[str, ...]) -> chess.Board:
    b = root.copy(stack=False)
    for uci in moves:
        b.push_uci(uci)
    return b


def bfs(problem: Problem) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("BFS (queue)", False, depth_limit=problem.depth)
    frontier: Queue = Queue()
    frontier.enqueue(())
    visited: Dict[str, bool] = {state_key(problem.root): True}
    if problem.is_goal(problem.root):
        res.found = True
    while not frontier.is_empty() and not res.found:
        path = frontier.dequeue()
        board = _replay(problem.root, path)
        if len(path) >= problem.depth:
            continue
        res.visited += 1
        if res.visited > problem.max_nodes:
            res.truncated = True
            break
        for mv in board.legal_moves:
            board.push(mv)
            key = state_key(board)
            if key not in visited:
                visited[key] = True
                res.generated += 1
                child = path + (mv.uci(),)
                if problem.is_goal(board):  # goal test on generation: BFS stays optimal
                    res.found, res.path = True, problem.to_san(child)
                    board.pop()
                    break
                frontier.enqueue(child)
            board.pop()
        res.max_frontier = max(res.max_frontier, len(frontier))
    res.elapsed_ms = (time.perf_counter() - t0) * 1000
    return res


def dfs(problem: Problem) -> SearchResult:
    """Iterative depth-limited DFS with an explicit stack."""
    t0 = time.perf_counter()
    res = SearchResult("DFS (stack)", False, depth_limit=problem.depth)
    frontier: Stack = Stack()
    frontier.push(())
    # state -> shallowest depth seen; a state reached again at a shallower depth
    # must be re-expanded, otherwise depth-limited DFS can miss goals.
    best_depth: Dict[str, int] = {state_key(problem.root): 0}
    while not frontier.is_empty():
        path = frontier.pop()
        board = _replay(problem.root, path)
        if problem.is_goal(board):
            res.found, res.path = True, problem.to_san(path)
            break
        if len(path) >= problem.depth:
            continue
        res.visited += 1
        if res.visited > problem.max_nodes:
            res.truncated = True
            break
        children = []
        for mv in board.legal_moves:
            board.push(mv)
            key = state_key(board)
            d = len(path) + 1
            if best_depth.get(key, 1 << 30) > d:
                best_depth[key] = d
                children.append(mv)
            board.pop()
        # Push in reverse so the first legal move is explored first.
        for mv in reversed(children):
            frontier.push(path + (mv.uci(),))
            res.generated += 1
        res.max_frontier = max(res.max_frontier, len(frontier))
    res.elapsed_ms = (time.perf_counter() - t0) * 1000
    return res


def dfs_recursive(problem: Problem) -> SearchResult:
    """Depth-limited DFS using the call stack (recursion)."""
    t0 = time.perf_counter()
    res = SearchResult("DFS (recursive)", False, depth_limit=problem.depth)
    best_depth: Dict[str, int] = {state_key(problem.root): 0}
    board = problem.root.copy()
    path: List[str] = []

    def visit(depth: int) -> bool:
        if problem.is_goal(board):
            return True
        if depth >= problem.depth:
            return False
        res.visited += 1
        if res.visited > problem.max_nodes:
            res.truncated = True
            return False
        res.max_frontier = max(res.max_frontier, depth + 1)  # recursion depth
        for mv in list(board.legal_moves):
            board.push(mv)
            key = state_key(board)
            if best_depth.get(key, 1 << 30) > depth + 1:
                best_depth[key] = depth + 1
                res.generated += 1
                path.append(mv.uci())
                if visit(depth + 1):
                    board.pop()
                    return True
                path.pop()
            board.pop()
            if res.truncated:
                return False
        return False

    if visit(0):
        res.found, res.path = True, problem.to_san(tuple(path))
    res.elapsed_ms = (time.perf_counter() - t0) * 1000
    return res


def greedy_best_first(problem: Problem) -> SearchResult:
    t0 = time.perf_counter()
    res = SearchResult("Greedy best-first (heap)", False, depth_limit=problem.depth)
    frontier: PriorityQueue = PriorityQueue()
    frontier.push((), -problem.heuristic(problem.root))  # min-heap -> negate
    visited: Dict[str, bool] = {state_key(problem.root): True}
    while not frontier.is_empty():
        path = frontier.pop()
        board = _replay(problem.root, path)
        if problem.is_goal(board):
            res.found, res.path = True, problem.to_san(path)
            break
        if len(path) >= problem.depth:
            continue
        res.visited += 1
        if res.visited > problem.max_nodes:
            res.truncated = True
            break
        for mv in board.legal_moves:
            board.push(mv)
            key = state_key(board)
            if key not in visited:
                visited[key] = True
                res.generated += 1
                frontier.push(path + (mv.uci(),), -problem.heuristic(board))
            board.pop()
        res.max_frontier = max(res.max_frontier, len(frontier))
    res.elapsed_ms = (time.perf_counter() - t0) * 1000
    return res


ALGORITHMS: Dict[str, Callable[[Problem], SearchResult]] = {
    "BFS": bfs,
    "DFS": dfs,
    "DFS (recursive)": dfs_recursive,
    "Greedy best-first": greedy_best_first,
}


def compare(fen: str, goal: str = "mate", threshold: int = 300, depth: int = 3,
            max_nodes: int = 50_000, algorithms: Optional[List[str]] = None) -> List[SearchResult]:
    out = []
    for name in algorithms or list(ALGORITHMS):
        out.append(ALGORITHMS[name](Problem(fen, goal, threshold, depth, max_nodes)))
    return out


# ------------------------------------------------------------------ minimax
@dataclass
class AlphaBetaResult:
    move: Optional[str]          # SAN
    uci: Optional[str]
    score: int                   # centipawns from side to move
    nodes: int
    depth: int
    elapsed_ms: float
    pv: List[str] = field(default_factory=list)


def alphabeta_best_move(fen: str, depth: int = 3, quiescence: int = 4) -> AlphaBetaResult:
    """Negamax with alpha-beta pruning and MVV-LVA move ordering.

    A small built-in engine used when Stockfish is not installed. Moves are
    ordered with merge sort on the MVV-LVA score so that pruning is effective.
    """
    t0 = time.perf_counter()
    root = chess.Board(fen)
    nodes = 0

    def ordered(board: chess.Board, captures_only: bool = False):
        moves = [m for m in board.legal_moves if not captures_only or board.is_capture(m)]
        return merge_sort(moves, key=lambda m: mvv_lva(board, m), reverse=True)

    def qsearch(board: chess.Board, alpha: int, beta: int, qd: int) -> int:
        nonlocal nodes
        nodes += 1
        stand = evaluate(board, board.turn)
        if qd == 0 or board.is_game_over():
            return stand
        if stand >= beta:
            return stand
        alpha = max(alpha, stand)
        for mv in ordered(board, captures_only=True):
            board.push(mv)
            score = -qsearch(board, -beta, -alpha, qd - 1)
            board.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def negamax(board: chess.Board, d: int, alpha: int, beta: int, ply: int) -> Tuple[int, List[chess.Move]]:
        nonlocal nodes
        nodes += 1
        if board.is_checkmate():
            return -MATE_SCORE + ply, []  # prefer faster mates
        if board.is_game_over():
            return 0, []
        if d == 0:
            return qsearch(board, alpha, beta, quiescence), []
        best, best_line = -10 * MATE_SCORE, []
        for mv in ordered(board):
            board.push(mv)
            score, line = negamax(board, d - 1, -beta, -alpha, ply + 1)
            score = -score
            board.pop()
            if score > best:
                best, best_line = score, [mv] + line
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best, best_line

    if root.is_game_over():
        return AlphaBetaResult(None, None, 0, 0, depth, 0.0)
    score, line = negamax(root, depth, -10 * MATE_SCORE, 10 * MATE_SCORE, 0)
    pv, b = [], root.copy()
    for mv in line:
        pv.append(b.san(mv))
        b.push(mv)
    first = line[0] if line else None
    return AlphaBetaResult(pv[0] if pv else None, first.uci() if first else None, score, nodes,
                           depth, (time.perf_counter() - t0) * 1000, pv)
