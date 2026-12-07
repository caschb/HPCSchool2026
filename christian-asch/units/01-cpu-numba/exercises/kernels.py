"""Ejercicios: compilar el paso de calor con Numba y luego paralelizarlo.

Verifique con:  uv run pytest units/01-cpu-numba --target exercises
"""

import numba
import numpy as np
from numba import prange


# Ejercicio 1 (mínimo)
#  a) Compile esta función con Numba: agregue el decorador @numba.njit.
#  b) Mídala (vea el cuaderno), luego intercambie los dos ciclos para que el ciclo interno
#     recorra el eje contiguo, y mídala de nuevo. Los resultados no deben cambiar.
def step_numba(u: np.ndarray, out: np.ndarray, r: float) -> None:
    n0, n1 = u.shape
    for j in range(1, n1 - 1):
        for i in range(1, n0 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


# Ejercicio 2 (práctica): un paso paralelo.
# Copie aquí su step_numba terminado, use @numba.njit(parallel=True) y convierta
# el ciclo externo en un prange. Cada iteración debe escribir celdas que ninguna otra
# iteración escribe, y leer solo de `u`.
def step_numba_parallel(u: np.ndarray, out: np.ndarray, r: float) -> None:
    raise NotImplementedError("exercise 2")


# Ejercicio 3 (práctica): una reducción paralela.
# Devuelva la suma de las celdas interiores u[1:-1, 1:-1] con un ciclo prange y un
# acumulador escalar (`total += ...`); Numba convierte ese patrón en una
# reducción paralela segura.
def interior_sum_parallel(u: np.ndarray) -> float:
    raise NotImplementedError("exercise 3")


# Mantiene en uso la importación hasta que usted escriba los ejercicios 2 y 3.
_ = prange
