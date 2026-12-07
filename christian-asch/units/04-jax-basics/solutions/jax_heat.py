"""Solución: el modelo de calor en JAX, compilado como un solo ciclo y aplicado por lotes con vmap."""

from functools import partial

import jax
from jax import lax


def step(u: jax.Array, r: float | jax.Array) -> jax.Array:
    c = u[1:-1, 1:-1]
    interior = c + r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * c)
    # Los arreglos de JAX son inmutables: .at[...].set devuelve uno nuevo
    return u.at[1:-1, 1:-1].set(interior)


@partial(jax.jit, static_argnames="steps")
def run(u0: jax.Array, r: float | jax.Array, steps: int) -> jax.Array:
    # Un solo ciclo compilado: sin despacho a nivel de Python en cada paso.
    # Dentro de jit la actualización funcional puede hacerse en el lugar,
    # porque nadie más ve `u`.
    return lax.fori_loop(0, steps, lambda _, u: step(u, r), u0)


@partial(jax.jit, static_argnames="steps")
def run_many(u0: jax.Array, rs: jax.Array, steps: int) -> jax.Array:
    # vmap recorre solo el primer eje de rs; u0 y steps se comparten.
    return jax.vmap(lambda r: run(u0, r, steps))(rs)
