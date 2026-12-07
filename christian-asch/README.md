# Python for HPC: four sessions (Kabré or Google Colab)

Material for four two-hour sessions, each a notebook lesson with theory,
practice, and a checked exercise:

| Session | Lessons, in order |
|---|---|
| 1. Computación intranodo, teoría y Numba (Monday 11:00-13:00) | `units/01-cpu-numba`, `units/02-cpu-threads` |
| 2. Computación acelerada, teoría y JAX (Tuesday 08:30-10:30) | `units/03-gpu-concepts`, `units/04-jax-basics`, `units/05-jax-autodiff` |
| 3. Dask (Wednesday 11:00-13:00) | `units/06-dask` |
| 4. Visualización científica (Thursday 11:00-13:00) | `units/07-seaborn`, `units/08-holoviz` |

Agenda and preparation:
[`routes/sessions/kabre-week/README.md`](routes/sessions/kabre-week/README.md).

| What | Where |
|---|---|
| Lessons (notebook, exercises, checks) | `units/<unit>/`, one folder per lesson |
| The same lessons for Google Colab | `colab/<unit>.ipynb` |
| Shared code (heat step, measurement helpers, synthetic data) | `src/course_hpc/` |
| Slides for sessions 1 and 2 | `slides/02-cpu.pdf`, `slides/03-gpu.pdf` |
| NumPy refresher | [`docs/numpy-refresher.md`](docs/numpy-refresher.md) |

## Option A: Kabré (Open OnDemand)

Everything runs in JupyterLab through Open OnDemand, with the cluster's
`Python4HPC` environment.

1. **Start Jupyter**: *Interactive Apps > Jupyter*, 3 hours, with the queue
   and cores of the session:

   | Session | Queue | Cores | Memory |
   |---|---|---|---|
   | 1 | `kura` | 8 | 16 GB |
   | 2 | `nukwa-l40s` (or `nukwa-v100`) | 4 | 16 GB |
   | 3 | `kura` | 4 | 16 GB |
   | 4 | `kura` | 2 | 8 GB |

2. **Get the school repository**, once: in a JupyterLab terminal,

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git
   ```

   This material is then in `~/HPCSchool2026/christian-asch`. To receive
   later changes (the solutions, after each session), run `git pull` in
   `~/HPCSchool2026`.
3. **Set up your account, once**: open
   `HPCSchool2026/christian-asch/00-setup-kabre.ipynb` and run its cell
   (about three minutes), or in a terminal:

   ```bash
   cd ~/HPCSchool2026/christian-asch && bash jobs/kabre/setup-ondemand.sh
   ```

4. **Open a lesson** (`units/01-cpu-numba/lesson.ipynb` first) and choose the
   kernel **Course (Python4HPC)** in the kernel menu (reload the page if it
   is not listed). Its first cell prints the CPUs or GPU your session has.

From a terminal in `~/HPCSchool2026/christian-asch`, the commands in the lessons work as
written: `uv run pytest units/01-cpu-numba --target exercises` checks your
work. (On Kabré `uv run` is a small stand-in that runs the command in the
Python4HPC environment.) Generated data, results and caches stay inside
this directory (`datasets/generated/`, `results/`, `cache/`); git ignores
them.

## Option B: Google Colab

Use this when you cannot get a Jupyter session on Kabré. You need a Google
account and nothing else.

1. Open <https://colab.research.google.com>, *File > Upload notebook*, and
   choose the lesson's file from the `colab/` folder of this directory
   (`colab/01-cpu-numba.ipynb`, ...).
2. For session 2 only: *Runtime > Change runtime type > T4 GPU*.
3. Run the first code cell. It clones the school repository into the Colab
   machine and installs the missing packages (about a minute), then the
   lesson runs as on Kabré.
4. Edit the exercise files in the *Files* pane
   (`HPCSchool2026/christian-asch/units/<unit>/exercises/`); the last cell of each
   notebook checks them.

Differences from Kabré: a free Colab machine has 2 CPUs, so thread tables
stop at 2 threads; Dask workers are local processes instead of Slurm jobs;
the machine and your edits disappear when the runtime is recycled, so
download what you want to keep.

## Option C: your own machine

Not used during the school, and tested only on one laptop. With
[uv](https://docs.astral.sh/uv/) installed, in this directory:

```bash
uv sync --python 3.12 --extra sessions --extra local
uv run jupyter lab
```

Open a lesson from `units/` and, when asked for a kernel, choose
*Python 3 (ipykernel)*. The package list is in `pyproject.toml`.

On Linux with an NVIDIA GPU, add `--extra gpu` to the first command: it
installs CuPy and the CUDA build of JAX for session 2. Without it the JAX
lessons run on the CPU and `03-gpu-concepts` does not run.

Each unit's `README.md` lists its sections and exercises. The solutions are
added to each unit's `solutions/` folder after its session.
