"""Solución: un barrido de parámetros en bloques de tareas."""

import numpy as np

# La función de la tarea: calor total después de ``steps`` pasos para cada número de difusión.
# Los trabajadores la importan del paquete del curso instalado; una función definida en
# este archivo no podría importarla un trabajador en otro proceso.
from course_hpc.distributed import ensemble_chunk


def chunks(items: list, size: int) -> list[list]:
    if size < 1:
        raise ValueError("chunk size must be at least 1")
    return [items[i : i + size] for i in range(0, len(items), size)]


def chunked_sweep(
    client, n: int, steps: int, r_values: list[float], members_per_task: int
) -> np.ndarray:
    futures = [
        client.submit(ensemble_chunk, n, steps, chunk)
        for chunk in chunks(list(r_values), members_per_task)
    ]
    # gather devuelve los resultados en el orden de la lista de futuros, sin
    # importar el orden en que terminaron las tareas, así que al concatenar se
    # conserva el orden de r_values.
    return np.concatenate(client.gather(futures))
