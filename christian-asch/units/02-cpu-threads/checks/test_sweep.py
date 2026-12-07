import numba
import pytest


def available_counts():
    return sorted({1, min(2, numba.get_num_threads())})


def test_one_correct_record_per_thread_count_in_order(unit_module):
    counts = available_counts()
    records = unit_module("sweep.py").thread_sweep(34, counts, steps=3, repeat=2)
    assert [r["params"]["threads"] for r in records] == counts
    for r in records:
        assert r["correct"] is True
        assert r["params"]["n"] == 34 and r["params"]["steps"] == 3
        assert len(r["samples_s"]) == 2


def test_restores_thread_count_even_after_an_error(unit_module):
    sweep = unit_module("sweep.py").thread_sweep
    counts = available_counts()
    previous = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        sweep(18, counts, steps=1, repeat=1)
        assert numba.get_num_threads() == 1
        with pytest.raises(ValueError):
            sweep(18, [1, 10**6], steps=1, repeat=1)  # more threads than Numba's pool
        assert numba.get_num_threads() == 1
    finally:
        numba.set_num_threads(previous)
