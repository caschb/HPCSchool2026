"""Solución: grupos de hilos dimensionados para que trabajadores x hilos coincida con la asignación."""

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


def threads_per_worker(cores: int, workers: int) -> int:
    """Hilos que puede iniciar cada uno de ``workers`` procesos en ``cores`` núcleos físicos."""
    if cores < 1 or workers < 1:
        raise ValueError("cores and workers must be positive")
    if workers > cores:
        raise ValueError(f"{workers} workers cannot each have a core of their own on {cores} cores")
    # División entera: los núcleos sobrantes quedan ociosos en lugar de
    # repartirse de forma desigual.
    return cores // workers


def worker_environment(threads: int) -> dict[str, str]:
    """Variables de entorno que limitan a ``threads`` el grupo de hilos de cada biblioteca."""
    return dict.fromkeys(THREAD_VARIABLES, str(threads))
