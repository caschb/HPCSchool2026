"""JAX version of the heat model, supplied to lessons that build on it (jax-autodiff).

The jax-basics lesson asks learners to write ``run`` themselves; this copy lets
later lessons start from working code. Imported only in the ``jax`` environment.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax


def step(u: jax.Array, r: float | jax.Array) -> jax.Array:
    """One explicit step; returns a new array (JAX arrays are immutable)."""
    c = u[1:-1, 1:-1]
    interior = c + r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * c)
    return u.at[1:-1, 1:-1].set(interior)


@partial(jax.jit, static_argnames="steps")
def run(u0: jax.Array, r: float | jax.Array, steps: int) -> jax.Array:
    """``steps`` steps compiled as one XLA loop; ``steps`` is static (part of the compiled shape)."""
    return lax.fori_loop(0, steps, lambda _, u: step(u, r), u0)


def to_device(u: object, dtype: jnp.dtype | None = None) -> jax.Array:
    return jnp.asarray(u, dtype=dtype)
