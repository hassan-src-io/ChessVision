"""Hand-written container types used by the search algorithms.

The project commits to implementing its own stack, queue and priority queue
instead of relying on ``list``/``collections.deque``/``heapq`` so that their
behaviour and complexity can be explained and tested directly.
"""

from __future__ import annotations

from typing import Any, Callable, Generic, Iterator, List, Optional, TypeVar

T = TypeVar("T")


class _Node(Generic[T]):
    __slots__ = ("value", "next")

    def __init__(self, value: T, nxt: "Optional[_Node[T]]" = None) -> None:
        self.value = value
        self.next = nxt


class Stack(Generic[T]):
    """LIFO stack backed by a singly linked list. push/pop/peek are O(1)."""

    def __init__(self) -> None:
        self._top: Optional[_Node[T]] = None
        self._size = 0

    def push(self, value: T) -> None:
        self._top = _Node(value, self._top)
        self._size += 1

    def pop(self) -> T:
        if self._top is None:
            raise IndexError("pop from empty Stack")
        node = self._top
        self._top = node.next
        self._size -= 1
        return node.value

    def peek(self) -> T:
        if self._top is None:
            raise IndexError("peek at empty Stack")
        return self._top.value

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        node = self._top
        while node is not None:
            yield node.value
            node = node.next


class Queue(Generic[T]):
    """FIFO queue backed by a growable circular array.

    enqueue/dequeue are amortised O(1); the buffer doubles when full.
    """

    def __init__(self, capacity: int = 16) -> None:
        self._buf: List[Any] = [None] * max(1, capacity)
        self._head = 0
        self._size = 0

    def enqueue(self, value: T) -> None:
        if self._size == len(self._buf):
            self._grow()
        tail = (self._head + self._size) % len(self._buf)
        self._buf[tail] = value
        self._size += 1

    def dequeue(self) -> T:
        if self._size == 0:
            raise IndexError("dequeue from empty Queue")
        value = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % len(self._buf)
        self._size -= 1
        return value

    def peek(self) -> T:
        if self._size == 0:
            raise IndexError("peek at empty Queue")
        return self._buf[self._head]

    def _grow(self) -> None:
        old = self._buf
        self._buf = [None] * (2 * len(old))
        for i in range(self._size):
            self._buf[i] = old[(self._head + i) % len(old)]
        self._head = 0

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size


class PriorityQueue(Generic[T]):
    """Binary min-heap. push/pop are O(log n), peek is O(1).

    Items with equal priority are returned in insertion order (FIFO) thanks to
    a monotonically increasing sequence number used as a tie-breaker.
    """

    def __init__(self, key: Optional[Callable[[T], float]] = None) -> None:
        self._heap: List[tuple] = []  # (priority, seq, item)
        self._seq = 0
        self._key = key

    def push(self, item: T, priority: Optional[float] = None) -> None:
        if priority is None:
            if self._key is None:
                raise ValueError("priority required when no key function is set")
            priority = self._key(item)
        self._heap.append((priority, self._seq, item))
        self._seq += 1
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> T:
        if not self._heap:
            raise IndexError("pop from empty PriorityQueue")
        last = self._heap.pop()
        if not self._heap:
            return last[2]
        top = self._heap[0]
        self._heap[0] = last
        self._sift_down(0)
        return top[2]

    def peek(self) -> T:
        if not self._heap:
            raise IndexError("peek at empty PriorityQueue")
        return self._heap[0][2]

    def peek_priority(self) -> float:
        if not self._heap:
            raise IndexError("peek at empty PriorityQueue")
        return self._heap[0][0]

    @staticmethod
    def _less(a: tuple, b: tuple) -> bool:
        return (a[0], a[1]) < (b[0], b[1])

    def _sift_up(self, i: int) -> None:
        heap = self._heap
        while i > 0:
            parent = (i - 1) // 2
            if self._less(heap[i], heap[parent]):
                heap[i], heap[parent] = heap[parent], heap[i]
                i = parent
            else:
                break

    def _sift_down(self, i: int) -> None:
        heap = self._heap
        n = len(heap)
        while True:
            left, right = 2 * i + 1, 2 * i + 2
            smallest = i
            if left < n and self._less(heap[left], heap[smallest]):
                smallest = left
            if right < n and self._less(heap[right], heap[smallest]):
                smallest = right
            if smallest == i:
                return
            heap[i], heap[smallest] = heap[smallest], heap[i]
            i = smallest

    def is_empty(self) -> bool:
        return not self._heap

    def __len__(self) -> int:
        return len(self._heap)
