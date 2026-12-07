"""Soluciones: paso serial compilado, paso paralelo, reducción paralela."""

import numba
import numpy as np
from numba import prange


@numba.njit
def step_numba(u: np.ndarray, out: np.ndarray, r: float) -> None:
    n0, n1 = u.shape
    # Ciclo interno sobre j: las iteraciones consecutivas tocan direcciones
    # consecutivas de un arreglo en orden C, así que cada línea de caché que se
    # trae se usa completa.
    for i in range(1, n0 - 1):
        for j in range(1, n1 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


@numba.njit(parallel=True)
def step_numba_parallel(u: np.ndarray, out: np.ndarray, r: float) -> None:
    n0, n1 = u.shape
    # Las filas se reparten entre los hilos. Cada iteración escribe solo la fila
    # i de `out` y lee solo de `u`, así que las iteraciones son independientes
    # en cualquier orden.
    for i in prange(1, n0 - 1):
        for j in range(1, n1 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


@numba.njit(parallel=True)
def interior_sum_parallel(u: np.ndarray) -> float:
    n0, n1 = u.shape
    total = 0.0
    # Numba reconoce `total += ...` dentro de un prange como una reducción: cada
    # hilo suma sus propias filas y luego se combinan las sumas parciales. El
    # orden de las sumas difiere del de una suma serial, así que el resultado
    # puede diferir en los últimos bits y cambiar con la cantidad de hilos.
    for i in prange(1, n0 - 1):
        for j in range(1, n1 - 1):
            total += u[i, j]
    return total
