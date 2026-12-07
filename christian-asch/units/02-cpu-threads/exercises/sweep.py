"""Ejercicio: un barrido de cantidad de hilos que produce registros de medición.

Verifique con:  uv run pytest units/02-cpu-threads --target exercises
"""

from typing import Any

import numba
import numpy as np

from course_hpc import checks, heat
from course_hpc.heat_numba import step_numba_parallel
from course_hpc.measure import Record, time_call


def thread_sweep(n: int, thread_counts: list[int], steps: int = 10, repeat: int = 5) -> list[dict[str, Any]]:
    """Mide ``heat.run(u0, steps, step=step_numba_parallel)`` una vez por cantidad de hilos.

    Requisitos:
    - verifique el resultado contra ``heat.exact_discrete`` una vez por cantidad de
      hilos (``heat.default_tolerance``) y guarde ``correct`` en el registro;
    - fije la cantidad de hilos con ``numba.set_num_threads`` y regístrela en
      ``params["threads"]``; params también debe contener ``n`` y ``steps``;
    - devuelva ``Record(...).to_dict()`` por cada cantidad de hilos, en el orden dado;
    - deje la cantidad de hilos de Numba como estaba antes de la llamada, aunque ocurra un error.
    """
    raise NotImplementedError


# Importaciones que se conservan para el ejercicio.
_ = (numba, np, checks, Record, time_call)
