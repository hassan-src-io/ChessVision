import random

import pytest

from chessvision.datastructures import PriorityQueue, Queue, Stack


def test_stack_lifo():
    s = Stack()
    for i in range(5):
        s.push(i)
    assert len(s) == 5 and s.peek() == 4
    assert [s.pop() for _ in range(5)] == [4, 3, 2, 1, 0]
    assert s.is_empty()
    with pytest.raises(IndexError):
        s.pop()


def test_queue_fifo_and_growth():
    q = Queue(capacity=2)
    for i in range(10):
        q.enqueue(i)
    assert [q.dequeue() for _ in range(5)] == [0, 1, 2, 3, 4]
    for i in range(10, 20):  # wrap around the circular buffer
        q.enqueue(i)
    assert q.peek() == 5
    assert [q.dequeue() for _ in range(len(q))] == list(range(5, 20))
    with pytest.raises(IndexError):
        q.dequeue()


def test_priority_queue_matches_sorted():
    rng = random.Random(0)
    values = [rng.randint(-1000, 1000) for _ in range(500)]
    pq = PriorityQueue()
    for v in values:
        pq.push(v, v)
    assert [pq.pop() for _ in range(len(values))] == sorted(values)


def test_priority_queue_ties_are_fifo():
    pq = PriorityQueue()
    for name in "abcde":
        pq.push(name, 1)
    pq.push("z", 0)
    assert pq.pop() == "z"
    assert "".join(pq.pop() for _ in range(5)) == "abcde"


def test_priority_queue_key_function():
    pq = PriorityQueue(key=len)
    for w in ["ccc", "a", "bb"]:
        pq.push(w)
    assert pq.peek() == "a" and pq.peek_priority() == 1
    assert [pq.pop() for _ in range(3)] == ["a", "bb", "ccc"]
