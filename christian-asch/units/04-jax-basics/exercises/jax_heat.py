"""Ejercicio: el modelo de calor en JAX, compilado como un solo ciclo.

1. ``step`` ya está dado. Complete ``run``: aplique ``step`` ``steps`` veces con
   ``jax.lax.fori_loop`` y compile la función entera con ``jax.jit``.
   ``steps`` decide la longitud del ciclo, así que debe ser un argumento
   *estático* (``jax.jit(..., static_argnames="steps")`` o ``functools.partial``).
2. Complete ``run_many``: los campos finales para un lote de coeficientes de
   difusión ``rs`` (forma ``(k,)``), con ``jax.vmap`` sobre ``run``.
   Devuelva la forma ``(k, n, n)``.

Verifique con:  uv run pytest units/04-jax-basics --target exercises
"""

import jax
import jax.numpy as jnp
from jax import lax


def step(u: jax.Array, r: float | jax.Array) -> jax.Array:
    c = u[1:-1, 1:-1]
    interior = c + r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * c)
    return u.at[1:-1, 1:-1].set(interior)  # Los arreglos de JAX son inmutables: .at[...].set devuelve uno nuevo


def run(u0: jax.Array, r: float | jax.Array, steps: int) -> jax.Array:
    raise NotImplementedError("exercise 1")


def run_many(u0: jax.Array, rs: jax.Array, steps: int) -> jax.Array:
    raise NotImplementedError("exercise 2")


_ = (jnp, lax)
