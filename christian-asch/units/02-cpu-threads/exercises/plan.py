"""Exercise: size thread pools so that workers x threads matches the allocation.

Check with:  uv run pytest units/02-cpu-threads --target exercises -k plan
"""

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)


def threads_per_worker(cores: int, workers: int) -> int:
    """Threads each of ``workers`` processes may start on ``cores`` physical cores.

    Use all cores without oversubscribing: workers * threads must not exceed
    cores. Raise ValueError if there are more workers than cores (each worker
    needs at least one), or if either number is not positive.
    """
    raise NotImplementedError


def worker_environment(threads: int) -> dict[str, str]:
    """Environment variables that limit every library's pool to ``threads``.

    Return a dict mapping each name in THREAD_VARIABLES to ``str(threads)``.
    They must be set before the worker imports the libraries.
    """
    raise NotImplementedError
