"""Numba versions of the heat step, used as supplied starting points by later lessons.

The cpu-numba lesson asks learners to write these themselves; its solution file
is the teaching version. These copies exist so that lessons on threads, scaling,
or plotting can start from a working kernel without depending on that lesson.
"""

from __future__ import annotations

import numba
from numba import prange

from course_hpc.heat import Array


@numba.njit(cache=True)
def step_numba(u: Array, out: Array, r: float) -> None:
    n0, n1 = u.shape
    for i in range(1, n0 - 1):
        for j in range(1, n1 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


@numba.njit(parallel=True, cache=True)
def step_numba_parallel(u: Array, out: Array, r: float) -> None:
    n0, n1 = u.shape
    # Parallelise over rows: each thread writes whole contiguous rows of `out`,
    # so threads never write the same cache line except at chunk edges.
    for i in prange(1, n0 - 1):
        for j in range(1, n1 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


@numba.njit(parallel=True, cache=True)
def run_numba_parallel(u0: Array, steps: int, r: float) -> Array:
    """Whole time loop compiled, to remove per-step dispatch from Python."""
    a = u0.copy()
    b = u0.copy()
    n0, n1 = a.shape
    for _ in range(steps):
        for i in prange(1, n0 - 1):
            for j in range(1, n1 - 1):
                b[i, j] = a[i, j] + r * (
                    a[i + 1, j] + a[i - 1, j] + a[i, j + 1] + a[i, j - 1] - 4.0 * a[i, j]
                )
        a, b = b, a
    return a
