"""Ejercicio: un barrido de hiperparámetros en bloques de tareas.

``train_chunk`` (importada) entrena un modelo por configuración de una lista
(cada configuración es un diccionario ``{"hidden": ..., "lr": ...}``) y
devuelve un diccionario de resultados por modelo. Complete:

1. ``chunks``: divida una lista en trozos consecutivos de a lo sumo ``size`` elementos;
2. ``chunked_sweep``: envíe una tarea de Dask por bloque con
   ``client.submit(train_chunk, bloque, **options)``, reúna los resultados y
   devuélvalos como una sola lista **en el orden de ``configs``** (las tareas
   pueden terminar en cualquier orden).

Verifique con:  uv run pytest units/06-dask --target exercises
"""

# La función de la tarea. Los trabajadores la importan del paquete del curso instalado;
# una función definida en este archivo no podría importarla un trabajador en otro proceso.
from course_hpc.mnist import train_chunk


def chunks(items: list, size: int) -> list[list]:
    raise NotImplementedError("part 1")


def chunked_sweep(client, configs: list[dict], configs_per_task: int, **options) -> list[dict]:
    """Train every configuration on the cluster; ``options`` (epochs, train_size, ...) go to ``train_chunk``."""
    raise NotImplementedError("part 2")
