"""Binary MinHeap (priority queue) built from scratch.

Used by Greedy Best-First search in chessvision/search/greedy.py.

Stored implicitly in an array: for index i, parent = (i - 1) // 2,
children = 2i + 1 and 2i + 2.

Complexity: push O(log n), pop_min O(log n), peek O(1), heapify O(n).
Ties on priority are broken by insertion order so behaviour is deterministic.
"""

from __future__ import annotations

from typing import Generic, Iterable, TypeVar

T = TypeVar("T")


class MinHeap(Generic[T]):
    def __init__(self) -> None:
        # Each entry: (priority, insertion_counter, item)
        self._data: list[tuple[float, int, T]] = []
        self._counter = 0

    # ---- public API -------------------------------------------------
    def push(self, priority: float, item: T) -> None:
        """Insert item with the given priority. O(log n)."""
        self._data.append((priority, self._counter, item))
        self._counter += 1
        self._sift_up(len(self._data) - 1)

    def pop_min(self) -> tuple[float, T]:
        """Remove and return (priority, item) with smallest priority. O(log n)."""
        if not self._data:
            raise IndexError("pop from empty MinHeap")
        top = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return top[0], top[2]

    def peek(self) -> tuple[float, T]:
        """Return (priority, item) with smallest priority without removing. O(1)."""
        if not self._data:
            raise IndexError("peek from empty MinHeap")
        return self._data[0][0], self._data[0][2]

    def is_empty(self) -> bool:
        return not self._data

    def __len__(self) -> int:
        return len(self._data)

    @classmethod
    def from_iterable(cls, pairs: Iterable[tuple[float, T]]) -> "MinHeap[T]":
        """Build a heap from (priority, item) pairs in O(n) using bottom-up heapify."""
        heap: MinHeap[T] = cls()
        for priority, item in pairs:
            heap._data.append((priority, heap._counter, item))
            heap._counter += 1
        for i in range(len(heap._data) // 2 - 1, -1, -1):
            heap._sift_down(i)
        return heap

    # ---- internals --------------------------------------------------
    def _less(self, i: int, j: int) -> bool:
        return self._data[i][:2] < self._data[j][:2]

    def _swap(self, i: int, j: int) -> None:
        self._data[i], self._data[j] = self._data[j], self._data[i]

    def _sift_up(self, i: int) -> None:
        while i > 0:
            parent = (i - 1) // 2
            if self._less(i, parent):
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i: int) -> None:
        n = len(self._data)
        while True:
            left, right = 2 * i + 1, 2 * i + 2
            smallest = i
            if left < n and self._less(left, smallest):
                smallest = left
            if right < n and self._less(right, smallest):
                smallest = right
            if smallest == i:
                break
            self._swap(i, smallest)
            i = smallest

    def __repr__(self) -> str:
        return f"MinHeap(size={len(self._data)})"
