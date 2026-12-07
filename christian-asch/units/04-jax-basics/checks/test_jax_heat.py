import numpy as np
import pytest

from course_hpc import checks, heat

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(autouse=True)
def float64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [3, 17, 64])
def test_run_matches_exact_solution(unit_module, n, dtype):
    run = unit_module("jax_heat.py").run
    result = np.asarray(run(jnp.asarray(heat.sine_mode(n, dtype)), dtype(0.2), 100))
    assert result.dtype == dtype
    checks.assert_matches(
        result, heat.exact_discrete(n, 100, dtype=dtype), **heat.default_tolerance(dtype)
    )


def test_run_is_compiled_with_static_steps(unit_module):
    run = unit_module("jax_heat.py").run
    assert hasattr(run, "lower"), "wrap run with jax.jit"
    # Lowering must succeed with a concrete step count and traced field and r.
    run.lower(jnp.zeros((8, 8)), 0.2, steps=5)


def test_run_many_matches_individual_runs(unit_module):
    module = unit_module("jax_heat.py")
    u0 = jnp.asarray(heat.hot_spot(24))
    rs = jnp.array([0.05, 0.1, 0.2, 0.25])
    batch = np.asarray(module.run_many(u0, rs, 30))
    assert batch.shape == (4, 24, 24)
    for k, r in enumerate(rs):
        expected = heat.run(heat.hot_spot(24), 30, float(r))
        checks.assert_matches(batch[k], expected, rtol=0, atol=1e-12)
