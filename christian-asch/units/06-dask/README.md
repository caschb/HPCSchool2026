# Dask: task graphs and a parameter sweep on Slurm-backed workers

Build and run task graphs, measure how task size decides whether parallel scheduling pays, run a checked parameter sweep on workers started as Slurm jobs, and account for the resources held before cleaning up; compare with a job array.

| | |
|---|---|
| Time | 120 min |
| Environment | `cpu` |
| Hardware | The course CPU environment; on Kabré a kura Jupyter session with 4+ cores, and permission to start worker jobs on kura (validated 2026-10-05). Elsewhere local workers stand in |
| Status | draft |
| Exit artifact | A completed, spot-checked distributed sweep with a measured justification of its task size |

## Outcomes

- Describe task graphs, schedulers, workers, and when a job array is the better tool
- Choose a task size from measured scheduling overhead
- Run a checked parameter sweep on Slurm-backed workers configured from the site profile
- Account for the resources workers hold and clean them up

## Prerequisites

- Python functions
- Independent tasks versus coupled computations (bridge note at the top)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Task graphs, chunks, and when a job array is enough | 20 | core | `#task-graphs` |
| A local cluster and the size of a task | 25 | core | `#local-graph` |
| A parameter sweep on Slurm-backed workers | 50 | core | `#slurm-sweep` |
| Compare, account for resources, and clean up | 25 | core | `#compare-and-cleanup` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| A sweep in chunks | minimum | `local-graph` | `exercises/sweep.py` | `solutions/sweep.py` |

Check your work with `uv run pytest units/06-dask --target exercises`; `uv run pytest units/06-dask` checks the reference answers.
