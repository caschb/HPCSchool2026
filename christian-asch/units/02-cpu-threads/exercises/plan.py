"""Ejercicio: dimensionar los grupos de hilos para que trabajadores x hilos coincida con la asignación.

Verifique con:  uv run pytest units/02-cpu-threads --target exercises -k plan
"""

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


def threads_per_worker(cores: int, workers: int) -> int:
    """Hilos que puede iniciar cada uno de ``workers`` procesos en ``cores`` núcleos físicos.

    Use todos los núcleos sin sobresuscribir: workers * hilos no debe superar
    cores. Lance ValueError si hay más trabajadores que núcleos (cada trabajador
    necesita al menos uno), o si alguno de los dos números no es positivo.
    """
    raise NotImplementedError


def worker_environment(threads: int) -> dict[str, str]:
    """Variables de entorno que limitan a ``threads`` el grupo de hilos de cada biblioteca.

    Devuelva un dict que asigne ``str(threads)`` a cada nombre de THREAD_VARIABLES.
    Deben fijarse antes de que el trabajador importe las bibliotecas.
    """
    raise NotImplementedError
