"""Ejercicio: ¿cuándo conviene pasar un cálculo a la GPU?

Una simulación ejecuta ``steps`` pasos de tiempo. En la CPU cada paso toma
``cpu_step_s``. En la GPU cada paso toma ``gpu_step_s``, pero primero hay que
copiar la malla a la GPU y luego copiar el resultado de vuelta, lo cual toma
``transfer_s`` en total, una sola vez.

Verifique con:  uv run pytest units/03-gpu-concepts --target exercises
"""


def gpu_total_s(steps: int, gpu_step_s: float, transfer_s: float) -> float:
    """Tiempo de GPU de extremo a extremo para ``steps`` pasos, incluidas ambas transferencias."""
    raise NotImplementedError


def break_even_steps(cpu_step_s: float, gpu_step_s: float, transfer_s: float) -> int | None:
    """Menor cantidad de pasos para la cual la GPU, de extremo a extremo, es estrictamente más rápida que la CPU.

    Devuelva ``None`` si la GPU nunca es más rápida (su tiempo por paso no es menor).
    Devuelva 1 si un solo paso ya paga las transferencias.
    """
    raise NotImplementedError
