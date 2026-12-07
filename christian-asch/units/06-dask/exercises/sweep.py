"""Exercise: a parameter sweep in chunks of tasks.

``ensemble_chunk`` (imported) runs a list of ensemble members. Complete:

1. ``chunks``: split a list into consecutive pieces of at most ``size`` items;
2. ``chunked_sweep``: submit one Dask task per chunk with ``client.submit``,
   gather the results, and return them as one array **in the order of
   ``r_values``** (tasks can finish in any order).

Check with:  uv run pytest units/06-dask --target exercises
"""

import numpy as np

# The task function: total heat after ``steps`` steps for each diffusion number.
# Workers import it from the installed course package; a function defined in
# this file could not be imported by a worker in another process.
from course_hpc.distributed import ensemble_chunk


def chunks(items: list, size: int) -> list[list]:
    raise NotImplementedError("part 1")


def chunked_sweep(client, n: int, steps: int, r_values: list[float], members_per_task: int) -> np.ndarray:
    raise NotImplementedError("part 2")
