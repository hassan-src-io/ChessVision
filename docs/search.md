# Module 3: Search & Engine

## Custom data structures (`chessvision/ds/`)

| Structure | Backing store | Used by | push / enqueue | pop / dequeue | peek |
|-----------|---------------|---------|----------------|---------------|------|
| `Stack` | dynamic array (end = top) | DFS | O(1) amortized | O(1) | O(1) |
| `Queue` | singly linked list, head + tail pointers | BFS | O(1) | O(1) | O(1) |
| `MinHeap` | array-based binary heap | Greedy Best-First | O(log n) | O(log n) | O(1) |

Notes for the viva:
- Queue uses a linked list because `list.pop(0)` is O(n); with head/tail pointers both ends are O(1).
- MinHeap parent/child indices: parent = (i-1)//2, children = 2i+1, 2i+2. Bottom-up heapify builds a heap in O(n).
- MinHeap breaks priority ties by insertion order, so Greedy search is deterministic and easy to test.

## Status
- [x] Stack, Queue, MinHeap + tests
- [ ] state_graph.py, bfs.py, dfs.py, greedy.py
- [ ] heuristic.py, benchmark.py
- [ ] stockfish_engine.py, analysis_panel.py
