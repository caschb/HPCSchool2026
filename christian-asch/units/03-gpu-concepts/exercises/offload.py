"""Exercise: when does moving a calculation to the GPU pay off?

A simulation runs ``steps`` time steps. On the CPU each step takes
``cpu_step_s``. On the GPU each step takes ``gpu_step_s``, but the grid must
first be copied to the GPU and the result copied back, which takes
``transfer_s`` in total, once.

Check with:  uv run pytest units/03-gpu-concepts --target exercises
"""


def gpu_total_s(steps: int, gpu_step_s: float, transfer_s: float) -> float:
    """End-to-end GPU time for ``steps`` steps, including both transfers."""
    raise NotImplementedError


def break_even_steps(cpu_step_s: float, gpu_step_s: float, transfer_s: float) -> int | None:
    """Smallest number of steps for which the GPU end to end is strictly faster than the CPU.

    Return ``None`` if the GPU is never faster (its per-step time is not lower).
    Return 1 if even one step pays for the transfers.
    """
    raise NotImplementedError
