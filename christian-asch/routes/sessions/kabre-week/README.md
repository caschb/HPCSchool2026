# Four two-hour sessions (Kabré, with Google Colab as the fallback)

Four sessions of a week-long school whose other sessions are taught by
other instructors. Each one is self-contained: theory first (slides or the
lesson's own concept sections), then practice in a notebook with a checked
exercise.

| Session | When | Outcome |
|---|---|---|
| 1. Computación intranodo, teoría y Numba | Monday 11:00-13:00 | a compiled, parallel heat step and a thread sweep that shows where scaling stops |
| 2. Computación acelerada, teoría y JAX | Tuesday 08:30-10:30 | a jitted solver with a validated CPU/GPU comparison, and a parameter fitted by automatic differentiation |
| 3. Dask | Wednesday 11:00-13:00 | a checked parameter sweep on Dask workers with a measured choice of task size |
| 4. Visualización científica (Seaborn, HoloViews) | Thursday 11:00-13:00 | a statistical figure whose band is named, and an interactive view exported with its provenance |

## Audience and prerequisites

Python and NumPy users (`docs/numpy-refresher.md`). No session assumes
another: every lesson starts with a bridge note that states what it uses
(the heat-diffusion example, how timings are reported, the synthetic
weather-station data) and supplies its own starting code and reference
data.

## Agenda

**Session 1 - Monday: Computación intranodo, teoría y Numba** (11:00-13:00)

| Time | Min | Activity | Shared material |
|---|---:|---|---|
| 11:00-11:25 | 25 | Theory (slides): cores and caches, processes and threads, what limits parallel speed |  |
| 11:25-12:10 | 45 | Compiling loops with Numba, serial and parallel | [`cpu-numba`](../../../units/01-cpu-numba/README.md): Compile a loop with numba.njit; Compilation versus steady state; A parallel loop with prange (exercises: numba-step, parallel-step) |
| 12:10-12:55 | 45 | Threads, cores, and oversubscription | [`cpu-threads`](../../../units/02-cpu-threads/README.md): What your allocation gives you, and what libraries assume; Oversubscription; Python threads and the GIL; A thread sweep with records (exercises: pool-sizing, thread-sweep) |
| 12:55-13:00 | 5 | Discussion: where did scaling stop, and why? |  |

**Session 2 - Tuesday: Computación acelerada, teoría y JAX** (08:30-10:30)

| Time | Min | Activity | Shared material |
|---|---:|---|---|
| 08:30-08:50 | 20 | Theory (slides): how a GPU executes work, kernels and warps, memory and transfers |  |
| 08:50-09:15 | 25 | How a GPU executes work, and what it costs to get data there | [`gpu-concepts`](../../../units/03-gpu-concepts/README.md): Many slow workers, launched from the CPU; Device memory and the cost of getting there; Precision is a hardware choice too (exercises: break-even) |
| 09:15-10:05 | 50 | JAX: arrays, jit, and vmap | [`jax-basics`](../../../units/04-jax-basics/README.md): JAX arrays and jit; vmap: batches without writing loops; A validated CPU/GPU comparison (exercises: jit-loop, vmap-batch) |
| 10:05-10:30 | 25 | Automatic differentiation and a parameter fit | [`jax-autodiff`](../../../units/05-jax-autodiff/README.md): Derivatives of programs; Fit a diffusion coefficient to an observation (exercises: fit-diffusion) |

**Session 3 - Wednesday: Dask** (11:00-13:00)

| Time | Min | Activity | Shared material |
|---|---:|---|---|
| 11:00-13:00 | 120 | Dask: task graphs and a parameter sweep on Slurm-backed workers | [`dask`](../../../units/06-dask/README.md): Task graphs, chunks, and when a job array is enough; A local cluster and the size of a task; A parameter sweep on Slurm-backed workers; Compare, account for resources, and clean up (exercises: chunked-sweep) |

**Session 4 - Thursday: Visualización científica (Seaborn, HoloViews)** (11:00-13:00)

| Time | Min | Activity | Shared material |
|---|---:|---|---|
| 11:00-11:30 | 30 | Statistical graphics with Seaborn | [`seaborn`](../../../units/07-seaborn/README.md): Long-form tables and distributions; Estimates and what their bands mean; Small multiples with shared axes (exercises: daily-cycle) |
| 11:30-13:00 | 90 | Scientific visualisation with HoloViz | [`holoviz`](../../../units/08-holoviz/README.md): Plotting principles; hvPlot and HoloViews views; Datashader: aggregate, then draw; Interactive exploration with Panel; Export a figure someone can reproduce (exercises: monthly-view) |

Teaching and practice: 480 min.

## Theory

Sessions 1 and 2 open with slides: the *CPU concepts* deck (cores, caches,
processes and threads, the GIL, Amdahl's law, the memory wall; 16 frames)
and the *GPU concepts* deck (execution model, kernels and warps, memory and
transfers, precision; 15 frames). They are the decks of the one-day course,
`02-cpu` and `03-gpu`, kept with the presentations rather than in this
repository. Sessions 3 and 4 have no slides: the theory is the first
section of each notebook (task graphs and schedulers; long-form tables and
plotting principles), taught from the notebook.

## Before the sessions

| Where | Setup |
|---|---|
| Kabré | Each learner clones the school repository to `~/HPCSchool2026` and, in `christian-asch/`, runs `00-setup-kabre.ipynb` once (about three minutes; it installs Dask, Seaborn, and the HoloViz packages next to the site `Python4HPC` environment, which already has Numba, CuPy, and JAX). Kernel: *Course (Python4HPC)*. See the README of this directory. |
| Google Colab | Nothing in advance. Each lesson has a copy in `colab/` whose first cell fetches the course and installs what is missing. |

Jupyter sessions on Kabré, started ten minutes before each session:

| Session | Queue | Cores | Memory | Hours |
|---|---|---|---|---|
| 1 | `kura` | 8 | 16 GB | 3 |
| 2 | `nukwa-l40s` or `nukwa-v100` | 4 | 16 GB | 3 |
| 3 | `kura` | 4 | 16 GB | 3 |
| 4 | `kura` | 2 | 8 GB | 3 |

## When Kabré's resources are not enough

The decision can be taken per session and per learner; the lessons are the
same files.

| Session | Kabré resource that can run out | On Colab |
|---|---|---|
| 1 | 8 CPUs per learner on `kura` | Works, with 2 CPUs: the thread tables stop at 2 threads. Show the 8-core outputs stored in the Kabré notebooks, and the reference records from an exclusive node that `cpu-threads` ships. |
| 2 | GPUs: 7 L40S and 4 V100 nodes, shared by everyone whose job lands on a node | Works on the free T4 runtime; float64 is slow on a T4, as on the L40S. Learners in pairs on Kabré and the rest on Colab is a reasonable split. |
| 3 | worker jobs: 2 per learner, 4 cores each, on top of the Jupyter session | Sections 1 and 2 are the same. Section 3 runs on local workers instead of Slurm jobs; demonstrate the Slurm-backed cluster from the instructor's Kabré session. |
| 4 | little (1-2 CPUs per learner) | Works. |

## Hardware and delivery profile

Kabré GPUs are shared
between the jobs on a node: label measurements taken there. No session has
been piloted with learners.

## Take-home extensions

Everything named here is in this directory.

- Session 1: the practice exercises that class time may not reach, the
  parallel step and parallel reduction in
  `units/01-cpu-numba/exercises/kernels.py` and the thread sweep in
  `units/02-cpu-threads/exercises/sweep.py`. Compare your own sweep with the
  records from an exclusive node,
  `units/02-cpu-threads/reference/heat-threads-kura.jsonl`.
- Session 2: the `vmap` exercise in
  `units/04-jax-basics/exercises/jax_heat.py`; the CPU/GPU comparison of
  `04-jax-basics` on another GPU (`colab/04-jax-basics.ipynb` on a T4).
- Session 3: the closing questions of `units/06-dask/lesson.ipynb`,
  including whether the sweep could have been a Slurm job array.
- Session 4: the `large` dataset in `08-holoviz` section 3; the Panel
  explorer `units/08-holoviz/supplied/explorer.py`, which can also be served
  as a web app (the command is at the top of the file).
