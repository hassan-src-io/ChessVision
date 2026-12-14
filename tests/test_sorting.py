import random

from chessvision.sorting import merge_sort


def test_merge_sort_random():
    rng = random.Random(1)
    for n in (0, 1, 2, 7, 100):
        data = [rng.random() for _ in range(n)]
        assert merge_sort(data) == sorted(data)
        assert merge_sort(data, reverse=True) == sorted(data, reverse=True)


def test_merge_sort_is_stable():
    data = [(1, "a"), (0, "b"), (1, "c"), (0, "d")]
    assert merge_sort(data, key=lambda t: t[0]) == [(0, "b"), (0, "d"), (1, "a"), (1, "c")]
    assert merge_sort(data, key=lambda t: t[0], reverse=True) == [(1, "a"), (1, "c"), (0, "b"), (0, "d")]
