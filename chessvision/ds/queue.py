"""Queue (FIFO) built from scratch. Used by BFS in chessvision/search/bfs.py.

Implemented as a singly linked list with head and tail pointers so that both
enqueue and dequeue are true O(1) (a plain list.pop(0) would be O(n)).
"""

from __future__ import annotations

from typing import Generic, Iterator, Optional, TypeVar

T = TypeVar("T")


class _Node(Generic[T]):
    __slots__ = ("value", "next")

    def __init__(self, value: T) -> None:
        self.value = value
        self.next: Optional[_Node[T]] = None


class Queue(Generic[T]):
    def __init__(self) -> None:
        self._head: Optional[_Node[T]] = None
        self._tail: Optional[_Node[T]] = None
        self._size = 0

    def enqueue(self, item: T) -> None:
        """Add item at the back. O(1)."""
        node = _Node(item)
        if self._tail is None:
            self._head = self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1

    def dequeue(self) -> T:
        """Remove and return the front item. O(1). Raises IndexError if empty."""
        if self._head is None:
            raise IndexError("dequeue from empty Queue")
        node = self._head
        self._head = node.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        return node.value

    def peek(self) -> T:
        """Return the front item without removing it. O(1)."""
        if self._head is None:
            raise IndexError("peek from empty Queue")
        return self._head.value

    def is_empty(self) -> bool:
        return self._size == 0

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[T]:
        """Iterate front to back without modifying the queue."""
        node = self._head
        while node is not None:
            yield node.value
            node = node.next

    def __repr__(self) -> str:
        return f"Queue({list(self)!r})"
