"""A STREAM-style triad to measure attainable memory bandwidth with Numba threads.

``a[i] = b[i] + s * c[i]`` reads two arrays and writes one. Counted bytes are
``3 * 8 * size`` for float64; caches that also read the destination before
writing it (write-allocate) move a fourth array's worth that is not counted,
as in the STREAM benchmark. Arrays must be much larger than the last-level
cache for the result to describe main memory.
"""

from __future__ import annotations

import numba
import numpy as np
from numba import prange


@numba.njit(parallel=True, cache=True)
def triad(a: np.ndarray, b: np.ndarray, c: np.ndarray, s: float) -> None:
    for i in prange(a.size):
        a[i] = b[i] + s * c[i]


def triad_bytes(size: int, itemsize: int = 8) -> int:
    return 3 * itemsize * size


def arrays(size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arrays first written by the parallel kernel's threads.

    On multi-socket machines memory pages live near the core that first writes
    them; initialising in parallel spreads them the way the benchmark reads them.
    """
    a, b, c = np.empty(size), np.empty(size), np.empty(size)
    _fill(a, 0.0)
    _fill(b, 1.0)
    _fill(c, 2.0)
    return a, b, c


@numba.njit(parallel=True, cache=True)
def _fill(x: np.ndarray, value: float) -> None:
    for i in prange(x.size):
        x[i] = value
