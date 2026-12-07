import numpy as np
import pytest

from course_hpc import checks, heat, heat_numba

STEP_FUNCTIONS = {
    "python": heat.step_python,
    "numpy": heat.step_numpy,
    "numba": heat_numba.step_numba,
    "numba-parallel": heat_numba.step_numba_parallel,
}


@pytest.mark.parametrize("name", STEP_FUNCTIONS)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [3, 4, 17, 64])
def test_step_matches_exact_discrete_solution(name, dtype, n):
    steps = 25 if name == "python" else 200
    u0 = heat.sine_mode(n, dtype)
    result = heat.run(u0, steps, heat.DEFAULT_R, STEP_FUNCTIONS[name])
    assert result.dtype == dtype
    checks.assert_matches(
        result, heat.exact_discrete(n, steps, dtype=dtype), **heat.default_tolerance(dtype)
    )


def test_compiled_time_loop_matches_exact_solution():
    n, steps = 65, 300
    result = heat_numba.run_numba_parallel(heat.sine_mode(n), steps, heat.DEFAULT_R)
    checks.assert_matches(
        result, heat.exact_discrete(n, steps), **heat.default_tolerance(np.float64)
    )


def test_tolerance_rejects_an_off_by_one_coefficient():
    # The default tolerance must be tight enough to catch a plausible kernel bug.
    def wrong_step(u, out, r):
        c = u[1:-1, 1:-1]
        out[1:-1, 1:-1] = c + r * (
            u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 3.99 * c
        )

    n, steps = 64, 20
    result = heat.run(heat.sine_mode(n), steps, heat.DEFAULT_R, wrong_step)
    assert not checks.compare(
        result, heat.exact_discrete(n, steps), **heat.default_tolerance(np.float64)
    ).passed


def test_run_keeps_boundary_and_input():
    u0 = heat.hot_spot(32)
    original = u0.copy()
    result = heat.run(u0, 50)
    np.testing.assert_array_equal(u0, original)
    assert np.all(result[0, :] == 0) and np.all(result[:, -1] == 0)


def test_discretisation_error_is_second_order():
    # Fixed physical time t; refine h with r fixed, so dt shrinks with h**2.
    errors = []
    for n in (17, 33, 65):
        h = heat.grid_spacing(n)
        steps = round(0.02 / (heat.DEFAULT_R * h * h))
        result = heat.run(heat.sine_mode(n), steps)
        errors.append(np.abs(result - heat.continuous_solution(n, steps)).max())
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all(ratios > 3.5), ratios  # second order gives a ratio near 4


def test_unstable_ratio_is_rejected():
    with pytest.raises(ValueError, match="stable"):
        heat.run(heat.sine_mode(8), 1, r=0.3)
