#!/bin/bash
# One-time setup of a Kabré course account for the PyTorch and Flax session,
# for Jupyter through Open OnDemand. It builds, with uv, one complete
# environment for both lessons (Python 3.12, PyTorch and JAX for the GPUs,
# Flax, Optax, pytest: what pyproject.toml lists) and registers it as the
# Jupyter kernel "DL (PyTorch y Flax)". It also installs a `uv` stand-in so the
# lessons' `uv run` commands use that environment.
#
#     cd ~/HPCSchool2026/josef-ruzicka && bash jobs/kabre/setup-ondemand.sh
#
# Run it inside the Jupyter session on a GPU node (a terminal, or
# 00-setup-kabre.ipynb); it downloads about 4 GB from PyPI, a few minutes,
# and the MNIST digits the lessons train on.
#
# Why not the site's mamba/Python4HPC: it has no PyTorch, and its JAX (0.5) is
# too old for the Flax NNX that the lessons use (Flax 0.12 needs JAX >= 0.10).
#
# Where things go. The environment (about 6 GB) does not fit well in the 10 GB home,
# and course accounts may have no /data directory, so it lives in node-local
# /tmp/$USER/python-dl-course (override the parent directory with
# COURSE_DATA_DIR). The interpreter and uv's cache go there as well. That
# directory exists only on the node that built it, and the next Jupyter session
# may land on another node: run this script at the start of every session. The
# path is the same on every node, so the kernelspec and the files in the home
# stay valid; on a node that already has the environment it finishes quickly.
# The home only gets the kernelspec, the uv stand-in and a small file naming
# the environment.
#
# An instructor can build the environment once in a directory everyone can
# read and let participants reuse it, which skips the download:
#
#     COURSE_VENV=/data/<instructor>/python-dl-course/venv bash jobs/kabre/setup-ondemand.sh
set -eu
cd "$(dirname "$0")/../.."
[ -f pyproject.toml ] && [ -d units ] || { echo "error: $(pwd) is not the course directory" >&2; exit 2; }
course_dir="$(pwd)"
echo "== $(date -Is) on $(hostname): course at $course_dir"

if [ -z "${COURSE_DATA_DIR:-}${COURSE_VENV:-}" ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "error: run this inside the Jupyter session on the GPU node, not on a login node:" >&2
    echo "       the environment goes to that node's /tmp" >&2
    exit 1
fi
data_dir="${COURSE_DATA_DIR:-/tmp/$USER}"
base="$data_dir/python-dl-course"
venv="${COURSE_VENV:-$base/venv}"
# A PYTHONPATH or a uv setting from the login environment (some point at
# node-local /tmp) would leak into the environment or into the build.
unset PYTHONPATH UV_PROJECT_ENVIRONMENT VIRTUAL_ENV

if [ -n "${COURSE_VENV:-}" ]; then
    echo "== reusing the environment in $venv"
    [ -x "$venv/bin/python" ] || { echo "error: $venv/bin/python does not exist" >&2; exit 1; }
else
    mkdir -p "$base" 2>/dev/null && [ -w "$base" ] || {
        echo "error: cannot write to $base. Set COURSE_DATA_DIR to another directory of yours" >&2
        echo "       (the environment needs about 6 GB; the home has 10 GB), or tell the instructor." >&2
        exit 1
    }
    if ! command -v uv >/dev/null 2>&1 || grep -q "Stand-in for uv on Kabré" "$(command -v uv)" 2>/dev/null; then
        [ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
        module load uv
    fi
    export UV_PROJECT_ENVIRONMENT="$venv" UV_CACHE_DIR="$base/uv-cache" UV_PYTHON_INSTALL_DIR="$base/python"
    echo "== building the environment in $venv with $(uv --version) (a few minutes the first time)"
    uv sync --python 3.12 --extra sessions --extra local --extra gpu
    # The cache only speeds up a rebuild; the environment no longer needs it.
    uv cache clean >/dev/null 2>&1 || true
    unset UV_PROJECT_ENVIRONMENT UV_CACHE_DIR UV_PYTHON_INSTALL_DIR
fi

echo "== uv stand-in and the environment's location"
mkdir -p "$HOME/.local/bin" "$HOME/.config/python-dl-course"
echo "$venv" > "$HOME/.config/python-dl-course/venv"
echo "$course_dir" > "$HOME/.config/python-dl-course/home"
# An account that has a real uv keeps it.
if [ ! -e "$HOME/.local/bin/uv" ] || grep -q "Stand-in for uv on Kabré" "$HOME/.local/bin/uv"; then
    install -m 755 jobs/kabre/uv-standin "$HOME/.local/bin/uv"
else
    echo "keeping the existing $HOME/.local/bin/uv: there, run the lessons' commands with $venv/bin/python -m"
fi
export PATH="$HOME/.local/bin:$PATH"
if ! grep -q "python-dl-course" "$HOME/.bashrc" 2>/dev/null; then
    printf '\n# python-dl-course: per-user tools (uv stand-in)\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.bashrc"
fi

echo "== Jupyter kernel"
# A GPU on Kabré is shared between the jobs of a node: JAX must not reserve 75% of its memory.
"$venv/bin/python" -m course_dl.cli install-kernel --name dl --display-name "DL (PyTorch y Flax)" \
    --env XLA_PYTHON_CLIENT_PREALLOCATE=false "COURSE_HOME=$course_dir"

echo "== MNIST (11 MB, once, into $course_dir/cache)"
COURSE_HOME="$course_dir" "$venv/bin/python" -m course_dl.cli data

echo "== checks"
if [ -n "${SLURM_JOB_ID:-}" ]; then
    uv run course-dl env
    uv run python - <<'PY'
import flax, jax, optax, torch
print("torch", torch.__version__, "| GPU for PyTorch:", torch.cuda.is_available())
print("jax", jax.__version__, "| devices:", jax.devices(), "| flax", flax.__version__, "| optax", optax.__version__)
PY
    uv run pytest -q -p no:cacheprovider tests 2>&1 | tail -n 1
else
    # A login node caps virtual memory at 4 GB, too little to import PyTorch.
    echo "not inside a Slurm job: skipping the import checks (the first cell of each lesson does them)"
fi
echo "== $(date -Is) done. In JupyterLab, choose the kernel 'DL (PyTorch y Flax)' (reload the page if it is not listed)."
