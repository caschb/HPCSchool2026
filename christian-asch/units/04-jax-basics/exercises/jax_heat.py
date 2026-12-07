"""Exercise: the heat model in JAX, compiled as one loop.

1. ``step`` is given. Complete ``run``: apply ``step`` ``steps`` times with
   ``jax.lax.fori_loop`` and compile the whole function with ``jax.jit``.
   ``steps`` decides the loop length, so it must be a *static* argument
   (``jax.jit(..., static_argnames="steps")`` or ``functools.partial``).
2. Complete ``run_many``: the final fields for a batch of diffusion
   coefficients ``rs`` (shape ``(k,)``), using ``jax.vmap`` over ``run``.
   Return shape ``(k, n, n)``.

Check with:  uv run pytest units/04-jax-basics --target exercises
"""

import jax
import jax.numpy as jnp
from jax import lax


def step(u: jax.Array, r: float | jax.Array) -> jax.Array:
    c = u[1:-1, 1:-1]
    interior = c + r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * c)
    return u.at[1:-1, 1:-1].set(interior)  # JAX arrays are immutable: .at[...].set returns a new one


def run(u0: jax.Array, r: float | jax.Array, steps: int) -> jax.Array:
    raise NotImplementedError("exercise 1")


def run_many(u0: jax.Array, rs: jax.Array, steps: int) -> jax.Array:
    raise NotImplementedError("exercise 2")


_ = (jnp, lax)
