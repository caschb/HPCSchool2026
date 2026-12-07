import numpy as np
import pytest

from course_hpc import heat

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.fixture(autouse=True)
def float64():
    jax.config.update("jax_enable_x64", True)


def observation(r_true, steps, noise=0.0, n=48):
    u0 = heat.hot_spot(n)
    field = heat.run(u0, steps, r_true)  # NumPy model: independent of the JAX code
    rng = np.random.default_rng(3)
    return jnp.asarray(u0), jnp.asarray(field + noise * rng.standard_normal(field.shape))


def test_loss_is_zero_at_the_true_coefficient(unit_module):
    fit = unit_module("fit.py")
    u0, observed = observation(0.125, 20)  # r = 0.125 is theta = 0
    assert float(fit.loss(0.0, u0, observed, 20)) < 1e-24
    assert float(fit.loss(1.0, u0, observed, 20)) > 1e-8


def test_gradient_matches_finite_differences(unit_module):
    fit = unit_module("fit.py")
    u0, observed = observation(0.17, 20)
    g = float(jax.grad(fit.loss)(0.3, u0, observed, 20))
    eps = 1e-5
    fd = (
        float(fit.loss(0.3 + eps, u0, observed, 20)) - float(fit.loss(0.3 - eps, u0, observed, 20))
    ) / (2 * eps)
    assert g == pytest.approx(fd, rel=1e-5)


@pytest.mark.parametrize(("r_true", "noise", "tolerance"), [(0.17, 0.0, 1e-4), (0.08, 0.002, 5e-3)])
def test_fit_recovers_the_coefficient(unit_module, r_true, noise, tolerance):
    u0, observed = observation(r_true, 30, noise)
    r = unit_module("fit.py").fit(u0, observed, 30, iterations=300)
    assert isinstance(r, float)
    assert r == pytest.approx(r_true, abs=tolerance)
