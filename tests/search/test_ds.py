import random

import pytest

from chessvision.ds import MinHeap, Queue, Stack


# ---------------- Stack ----------------
def test_stack_lifo_order():
    s = Stack()
    for x in (1, 2, 3):
        s.push(x)
    assert [s.pop(), s.pop(), s.pop()] == [3, 2, 1]


def test_stack_peek_len_empty():
    s = Stack()
    assert s.is_empty() and len(s) == 0
    s.push("a")
    assert s.peek() == "a" and len(s) == 1 and not s.is_empty()


def test_stack_empty_errors():
    s = Stack()
    with pytest.raises(IndexError):
        s.pop()
    with pytest.raises(IndexError):
        s.peek()


# ---------------- Queue ----------------
def test_queue_fifo_order():
    q = Queue()
    for x in (1, 2, 3):
        q.enqueue(x)
    assert [q.dequeue(), q.dequeue(), q.dequeue()] == [1, 2, 3]


def test_queue_reuse_after_empty():
    q = Queue()
    q.enqueue(1)
    q.dequeue()
    assert q.is_empty()
    q.enqueue(2)
    assert q.peek() == 2 and len(q) == 1


def test_queue_empty_errors_and_iter():
    q = Queue()
    with pytest.raises(IndexError):
        q.dequeue()
    with pytest.raises(IndexError):
        q.peek()
    for x in "abc":
        q.enqueue(x)
    assert list(q) == ["a", "b", "c"] and len(q) == 3


# ---------------- MinHeap ----------------
def test_heap_pops_in_priority_order():
    h = MinHeap()
    for p in (5, 1, 4, 2, 3):
        h.push(p, f"item{p}")
    assert [h.pop_min()[0] for _ in range(5)] == [1, 2, 3, 4, 5]


def test_heap_ties_are_fifo():
    h = MinHeap()
    h.push(1, "first")
    h.push(1, "second")
    h.push(1, "third")
    assert [h.pop_min()[1] for _ in range(3)] == ["first", "second", "third"]


def test_heap_peek_and_errors():
    h = MinHeap()
    with pytest.raises(IndexError):
        h.pop_min()
    with pytest.raises(IndexError):
        h.peek()
    h.push(2, "b")
    h.push(1, "a")
    assert h.peek() == (1, "a") and len(h) == 2


def test_heap_matches_sorted_on_random_data():
    rng = random.Random(42)
    values = [rng.randint(-1000, 1000) for _ in range(500)]
    h = MinHeap()
    for v in values:
        h.push(v, v)
    assert [h.pop_min()[0] for _ in values] == sorted(values)


def test_heap_from_iterable_heapify():
    rng = random.Random(7)
    values = [rng.random() for _ in range(200)]
    h = MinHeap.from_iterable((v, v) for v in values)
    assert [h.pop_min()[0] for _ in values] == sorted(values)
