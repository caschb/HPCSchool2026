# Compiling loops with Numba, serial and parallel

Compile the heat step with Numba, fix its memory access order, separate compilation from steady-state time, and parallelise it with prange, including a reduction and a race condition.

| | |
|---|---|
| Time | 45 min |
| Environment | `cpu` |
| Hardware | Any machine; 4 or more cores for section 3 (on Kabré, 8 cores in the Jupyter form) |
| Status | draft |
| Exit artifact | A correct compiled heat step and a timing plot that separates compilation from steady-state execution |

## Outcomes

- Compile a numerical loop with numba.njit and verify it against an independent reference
- Choose a loop order that follows the memory layout, and measure the difference
- Report compilation and steady-state time separately, and know what triggers recompilation
- Parallelise an independent loop with prange, recognise a race, and compare parallel reductions with a tolerance

## Prerequisites

- Python loops over 2-D arrays
- Reading a timing with median and spread (bridge note at the top of the lesson)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Compile a loop with numba.njit | 15 | core | `#jit-basics` |
| Compilation versus steady state | 10 | core | `#compile-vs-steady` |
| A parallel loop with prange | 20 | core | `#parallel-loop` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| Compile the heat step and fix its loop order | minimum | `jit-basics` | `exercises/kernels.py` | `solutions/kernels.py` |
| Parallel step and parallel reduction | practice | `parallel-loop` | `exercises/kernels.py` | `solutions/kernels.py` |

Check your work with `uv run pytest units/01-cpu-numba --target exercises`; `uv run pytest units/01-cpu-numba` checks the reference answers.
