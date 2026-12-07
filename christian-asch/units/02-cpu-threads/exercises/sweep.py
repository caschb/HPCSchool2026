"""Exercise: a thread-count sweep that produces measurement records.

Check with:  uv run pytest units/02-cpu-threads --target exercises
"""

from typing import Any

import numba
import numpy as np

from course_hpc import checks, heat
from course_hpc.heat_numba import step_numba_parallel
from course_hpc.measure import Record, time_call


def thread_sweep(n: int, thread_counts: list[int], steps: int = 10, repeat: int = 5) -> list[dict[str, Any]]:
    """Time ``heat.run(u0, steps, step=step_numba_parallel)`` once per thread count.

    Requirements:
    - check the result against ``heat.exact_discrete`` once per thread count
      (``heat.default_tolerance``) and store ``correct`` in the record;
    - set the thread count with ``numba.set_num_threads`` and record it in
      ``params["threads"]``; params must also hold ``n`` and ``steps``;
    - return ``Record(...).to_dict()`` for each thread count, in the given order;
    - leave Numba's thread count as it was before the call, even if an error occurs.
    """
    raise NotImplementedError


# Imports kept for the exercise.
_ = (numba, np, checks, Record, time_call)
