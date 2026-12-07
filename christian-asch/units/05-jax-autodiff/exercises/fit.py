"""Exercise: estimate the diffusion coefficient from an observed field by gradient descent.

The model is ``course_hpc.heat_jax.run(u0, r, steps)``. The optimiser works
on an unconstrained number ``theta``; ``r_from_theta`` maps it into the stable
range ``0 < r < 0.25``, so no optimiser step can make the scheme unstable.

1. ``loss``: mean squared difference between the model field for
   ``r_from_theta(theta)`` and ``observed``.
2. ``fit``: start from ``theta0`` and take ``iterations`` steps of the Adam
   optimiser (``optax.adam(learning_rate)``) using ``jax.grad(loss)``. Adam
   scales each step by a running estimate of the gradient's size, which
   matters here: the loss is about 1e-4, and so is its gradient. Return the
   final ``r`` as a Python float. The pattern:

       optimizer = optax.adam(learning_rate)
       state = optimizer.init(theta)
       updates, state = optimizer.update(grad, state)
       theta = optax.apply_updates(theta, updates)

Check with:  uv run pytest units/05-jax-autodiff --target exercises
"""

import jax
import jax.numpy as jnp
import optax

from course_hpc import heat_jax

R_MAX = 0.25


def r_from_theta(theta: jax.Array | float) -> jax.Array:
    return R_MAX * jax.nn.sigmoid(theta)


def loss(theta: jax.Array | float, u0: jax.Array, observed: jax.Array, steps: int) -> jax.Array:
    raise NotImplementedError("exercise part 1")


def fit(
    u0: jax.Array,
    observed: jax.Array,
    steps: int,
    theta0: float = 0.0,
    iterations: int = 200,
    learning_rate: float = 0.05,
) -> float:
    raise NotImplementedError("exercise part 2")


_ = (jnp, optax, heat_jax)
