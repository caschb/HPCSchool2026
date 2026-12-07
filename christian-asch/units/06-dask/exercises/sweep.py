"""Ejercicio: un barrido de parámetros en bloques de tareas.

``ensemble_chunk`` (importada) ejecuta una lista de miembros del ensamble. Complete:

1. ``chunks``: divida una lista en trozos consecutivos de a lo sumo ``size`` elementos;
2. ``chunked_sweep``: envíe una tarea de Dask por bloque con ``client.submit``,
   reúna los resultados y devuélvalos como un solo arreglo **en el orden de
   ``r_values``** (las tareas pueden terminar en cualquier orden).

Verifique con:  uv run pytest units/06-dask --target exercises
"""

import numpy as np

# La función de la tarea: calor total después de ``steps`` pasos para cada número de difusión.
# Los trabajadores la importan del paquete del curso instalado; una función definida en
# este archivo no podría importarla un trabajador en otro proceso.
from course_hpc.distributed import ensemble_chunk


def chunks(items: list, size: int) -> list[list]:
    raise NotImplementedError("part 1")


def chunked_sweep(client, n: int, steps: int, r_values: list[float], members_per_task: int) -> np.ndarray:
    raise NotImplementedError("part 2")
