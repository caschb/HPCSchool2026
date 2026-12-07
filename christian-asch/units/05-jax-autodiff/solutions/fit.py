"""Solución: ajuste por mínimos cuadrados del coeficiente de difusión con gradientes a través de la simulación."""

import jax
import jax.numpy as jnp
import optax

from course_hpc import heat_jax

R_MAX = 0.25


def r_from_theta(theta: jax.Array | float) -> jax.Array:
    return R_MAX * jax.nn.sigmoid(theta)


def loss(theta: jax.Array | float, u0: jax.Array, observed: jax.Array, steps: int) -> jax.Array:
    predicted = heat_jax.run(u0, r_from_theta(theta), steps)
    return jnp.mean((predicted - observed) ** 2)


def fit(
    u0: jax.Array,
    observed: jax.Array,
    steps: int,
    theta0: float = 0.0,
    iterations: int = 200,
    learning_rate: float = 0.05,
) -> float:
    optimizer = optax.adam(learning_rate)
    theta = jnp.asarray(theta0, dtype=u0.dtype)
    state = optimizer.init(theta)

    @jax.jit
    def update(theta: optax.Params, state: optax.OptState) -> tuple[optax.Params, optax.OptState]:
        # La diferenciación en modo reverso a través de `steps` pasos de tiempo
        # conserva cada campo intermedio para la pasada hacia atrás: la memoria
        # crece con `steps`.
        grad = jax.grad(loss)(theta, u0, observed, steps)
        updates, state = optimizer.update(grad, state)
        return optax.apply_updates(theta, updates), state

    params: optax.Params = theta
    for _ in range(iterations):
        params, state = update(params, state)
    return float(r_from_theta(jnp.asarray(params)))
