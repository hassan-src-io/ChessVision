"""Stack (LIFO) built from scratch. Used by DFS in chessvision/search/dfs.py.

Backed by a Python list used only as a raw array: we call append/pop at the
end, which are amortized O(1). No collections.deque or queue.LifoQueue.
"""

from __future__ import annotations

from typing import Generic, Iterator, TypeVar

T = TypeVar("T")


class Stack(Generic[T]):
    def __init__(self) -> None:
        self._items: list[T] = []

    def push(self, item: T) -> None:
        """Add item on top. O(1) amortized."""
        self._items.append(item)

    def pop(self) -> T:
        """Remove and return the top item. O(1). Raises IndexError if empty."""
        if not self._items:
            raise IndexError("pop from empty Stack")
        return self._items.pop()

    def peek(self) -> T:
        """Return the top item without removing it. O(1)."""
        if not self._items:
            raise IndexError("peek from empty Stack")
        return self._items[-1]

    def is_empty(self) -> bool:
        return not self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[T]:
        """Iterate from top to bottom without modifying the stack."""
        return reversed(self._items)

    def __repr__(self) -> str:
        return f"Stack({self._items!r})"
