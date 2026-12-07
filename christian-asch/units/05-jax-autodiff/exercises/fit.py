"""Ejercicio: estimar el coeficiente de difusión a partir de un campo observado, por descenso de gradiente.

El modelo es ``course_hpc.heat_jax.run(u0, r, steps)``. El optimizador trabaja
con un número sin restricciones ``theta``; ``r_from_theta`` lo lleva al rango
estable ``0 < r < 0.25``, así que ningún paso del optimizador puede volver
inestable el esquema.

1. ``loss``: diferencia cuadrática media entre el campo del modelo para
   ``r_from_theta(theta)`` y ``observed``.
2. ``fit``: parta de ``theta0`` y dé ``iterations`` pasos del optimizador Adam
   (``optax.adam(learning_rate)``) con ``jax.grad(loss)``. Adam escala cada
   paso con una estimación móvil del tamaño del gradiente, lo cual importa
   aquí: la pérdida es de alrededor de 1e-4, y su gradiente también. Devuelva
   el ``r`` final como un float de Python. El patrón:

       optimizer = optax.adam(learning_rate)
       state = optimizer.init(theta)
       updates, state = optimizer.update(grad, state)
       theta = optax.apply_updates(theta, updates)

Verifique con:  uv run pytest units/05-jax-autodiff --target exercises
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
