import math

import numba
import numpy as np
import pytest
from numba.core.registry import CPUDispatcher

from course_hpc import checks, heat


@pytest.mark.parametrize("n", [3, 4, 33, 100])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_step_numba_matches_exact_solution(unit_module, n, dtype):
    kernels = unit_module("kernels.py")
    assert isinstance(kernels.step_numba, CPUDispatcher), "decorate step_numba with @numba.njit"
    result = heat.run(heat.sine_mode(n, dtype), 50, step=kernels.step_numba)
    checks.assert_matches(
        result, heat.exact_discrete(n, 50, dtype=dtype), **heat.default_tolerance(dtype)
    )


@pytest.mark.parametrize("n", [3, 4, 33, 100])
def test_parallel_step_matches_exact_solution(unit_module, n):
    kernels = unit_module("kernels.py")
    result = heat.run(heat.sine_mode(n), 50, step=kernels.step_numba_parallel)
    checks.assert_matches(result, heat.exact_discrete(n, 50), **heat.default_tolerance(np.float64))


def test_parallel_step_is_independent_of_thread_count(unit_module):
    step = unit_module("kernels.py").step_numba_parallel
    u0 = heat.hot_spot(65)
    results = []
    previous = numba.get_num_threads()
    try:
        for threads in sorted({1, min(2, previous)}):
            numba.set_num_threads(threads)
            results.append(heat.run(u0, 20, step=step))
    finally:
        numba.set_num_threads(previous)
    # No reduction in the step: each cell is computed by the same arithmetic
    # whichever thread does it, so results must be bitwise identical.
    np.testing.assert_array_equal(results[0], results[-1])


@pytest.mark.parametrize("n", [3, 10, 257])
def test_parallel_sum_matches_exactly_rounded_sum(unit_module, n):
    u = heat.hot_spot(n)
    total = unit_module("kernels.py").interior_sum_parallel(u)
    # math.fsum is correctly rounded; a parallel sum may differ in the last bits.
    assert total == pytest.approx(math.fsum(u[1:-1, 1:-1].ravel()), rel=1e-12)
