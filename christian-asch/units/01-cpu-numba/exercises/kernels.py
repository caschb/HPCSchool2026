"""Exercises: compile the heat step with Numba, then parallelise it.

Check with:  uv run pytest units/01-cpu-numba --target exercises
"""

import numba
import numpy as np
from numba import prange


# Exercise 1 (minimum)
#  a) Compile this function with Numba: add the decorator @numba.njit.
#  b) Time it (see the notebook), then swap the two loops so the inner loop
#     runs along the contiguous axis, and time it again. Results must not change.
def step_numba(u: np.ndarray, out: np.ndarray, r: float) -> None:
    n0, n1 = u.shape
    for j in range(1, n1 - 1):
        for i in range(1, n0 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


# Exercise 2 (practice): a parallel step.
# Copy your finished step_numba here, use @numba.njit(parallel=True), and make
# the outer loop a prange. Each iteration must write cells no other iteration
# writes, and read only from `u`.
def step_numba_parallel(u: np.ndarray, out: np.ndarray, r: float) -> None:
    raise NotImplementedError("exercise 2")


# Exercise 3 (practice): a parallel reduction.
# Return the sum of the interior cells u[1:-1, 1:-1] using a prange loop and a
# scalar accumulator (`total += ...`); Numba turns that pattern into a safe
# parallel reduction.
def interior_sum_parallel(u: np.ndarray) -> float:
    raise NotImplementedError("exercise 3")


# Keep the import used until you write exercise 2 and 3.
_ = prange
