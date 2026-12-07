"""Solución: un barrido de cantidad de hilos que produce registros de medición."""

from typing import Any

import numba

from course_hpc import checks, heat
from course_hpc.heat_numba import step_numba_parallel
from course_hpc.measure import Record, time_call


def thread_sweep(
    n: int, thread_counts: list[int], steps: int = 10, repeat: int = 5
) -> list[dict[str, Any]]:
    """Mide ``heat.run(u0, steps, step=step_numba_parallel)`` una vez por cantidad de hilos."""
    u0 = heat.sine_mode(n)
    expected = heat.exact_discrete(n, steps)
    tolerance = heat.default_tolerance(u0.dtype)
    previous = numba.get_num_threads()
    records = []
    try:
        for threads in thread_counts:
            numba.set_num_threads(threads)
            check = checks.compare(
                heat.run(u0, steps, step=step_numba_parallel), expected, **tolerance
            )
            timing = time_call(lambda: heat.run(u0, steps, step=step_numba_parallel), repeat=repeat)
            records.append(
                Record(
                    case="heat-2d",
                    implementation="numba-parallel",
                    params={"n": n, "steps": steps, "dtype": "float64", "threads": threads},
                    boundary=f"heat.run(u0, {steps}) with step_numba_parallel",
                    timing=timing,
                    correct=check.passed,
                    check=check.as_dict(),
                ).to_dict()
            )
    finally:
        # Las celdas posteriores (y otras lecciones en el mismo kernel) no deben
        # heredar la última cantidad de hilos del barrido.
        numba.set_num_threads(previous)
    return records
