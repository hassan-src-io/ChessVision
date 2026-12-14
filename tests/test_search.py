import chess
import pytest

from chessvision.heuristics import evaluate, material_balance
from chessvision.search import Problem, alphabeta_best_move, bfs, compare, dfs, dfs_recursive, \
    greedy_best_first, state_key

BACK_RANK = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
FORK = "r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1"


@pytest.mark.parametrize("algo", [bfs, dfs, dfs_recursive, greedy_best_first])
def test_algorithms_find_mate(algo):
    res = algo(Problem(BACK_RANK, "mate", depth=3))
    assert res.found
    b = chess.Board(BACK_RANK)
    for san in res.path:
        b.push_san(san)
    assert b.is_checkmate() and b.turn == chess.BLACK


def test_bfs_finds_shortest():
    assert bfs(Problem(BACK_RANK, "mate", depth=3)).path == ["Rd8#"]


def test_material_goal_fork():
    res = bfs(Problem(FORK, "material", threshold=500, depth=3))
    assert res.found and res.path[0] == "Nc7+" and len(res.path) == 3


def test_depth_limit_respected():
    res = bfs(Problem(FORK, "material", threshold=500, depth=2))
    assert not res.found


def test_compare_runs_all():
    rows = compare(BACK_RANK, "mate", depth=1)
    assert len(rows) == 4 and all(r.found for r in rows)


def test_node_limit_truncates():
    res = bfs(Problem(chess.STARTING_FEN, "mate", depth=4, max_nodes=50))
    assert res.truncated and not res.found


def test_state_key_ignores_clocks():
    a = chess.Board("8/8/8/8/8/8/8/K6k w - - 0 1")
    b = chess.Board("8/8/8/8/8/8/8/K6k w - - 10 40")
    assert state_key(a) == state_key(b)


def test_heuristics():
    b = chess.Board()
    assert material_balance(b, chess.WHITE) == 0
    b = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")
    assert material_balance(b, chess.WHITE) == 900 and evaluate(b, chess.WHITE) > 800


def test_alphabeta_finds_mate_and_capture():
    assert alphabeta_best_move(BACK_RANK, depth=2).move == "Rd8#"
    # Free queen: black queen on d4 en prise to the e3 pawn.
    r = alphabeta_best_move("4k3/8/8/8/3q4/4P3/8/4K3 w - - 0 1", depth=2)
    assert r.move == "exd4"
