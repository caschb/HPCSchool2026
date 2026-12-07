"""Solución: el modelo de punto de equilibrio para pasar a la GPU un cálculo de pasos de tiempo."""

import math


def gpu_total_s(steps: int, gpu_step_s: float, transfer_s: float) -> float:
    """Tiempo de GPU de extremo a extremo para ``steps`` pasos, incluidas ambas transferencias."""
    return transfer_s + steps * gpu_step_s


def break_even_steps(cpu_step_s: float, gpu_step_s: float, transfer_s: float) -> int | None:
    """Menor cantidad de pasos para la cual la GPU, de extremo a extremo, es estrictamente más rápida que la CPU."""
    saving = cpu_step_s - gpu_step_s
    if saving <= 0:
        return None
    # Se necesita steps * saving > transfer_s: el menor entero estrictamente
    # mayor que el cociente. El redondeo del cociente puede dejar la estimación
    # a un paso de distancia, así que se resuelve con la misma comparación que
    # usa la definición.
    steps = max(1, math.floor(transfer_s / saving) + 1)
    while gpu_total_s(steps, gpu_step_s, transfer_s) >= steps * cpu_step_s:
        steps += 1
    while steps > 1 and gpu_total_s(steps - 1, gpu_step_s, transfer_s) < (steps - 1) * cpu_step_s:
        steps -= 1
    return steps
