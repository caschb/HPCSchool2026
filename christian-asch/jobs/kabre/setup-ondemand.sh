#!/bin/bash
# One-time setup of a Kabré course account for Jupyter through Open OnDemand,
# without uv. The site environment mamba/Python4HPC supplies Python 3.11,
# NumPy, SciPy, Numba, numba-cuda, Matplotlib, CuPy and ipykernel; this script
# adds, per user, the course package and the tools the lessons use (pytest,
# line_profiler, Ruff, ty, Polars for the reporting lesson, a CPU build of PyTorch for the Optuna lesson), a `uv` stand-in so the lessons' `uv run` commands
# work, and the Jupyter kernel "Course (Python4HPC)". About three minutes.
#
#     cd ~/HPCSchool2026/christian-asch && bash jobs/kabre/setup-ondemand.sh
#
# Run it inside the Jupyter session (terminal, or 00-setup-kabre.ipynb) or on
# a login node; it needs network access to PyPI.
set -eu
cd "$(dirname "$0")/../.."
[ -f pyproject.toml ] && [ -d units ] || { echo "error: $(pwd) is not the course directory" >&2; exit 2; }
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load mamba/Python4HPC
echo "== $(date -Is) on $(hostname): course at $(pwd), $(python3 --version)"

echo "== course package, what its lessons need (pyproject.toml, extra 'sessions') and tools, installed in the user site"
python3 -m pip install --user --quiet --editable ".[sessions]" line_profiler ruff ty
# PyTorch for the Optuna lesson, CPU build (about 1 GB installed; PyPI's build
# would add several GB of CUDA libraries to a 10 GB home). In the user site,
# so trials running as Slurm jobs on any kura node import the same build.
python3 -c "import torch" 2>/dev/null ||
    python3 -m pip install --user --quiet --index-url https://download.pytorch.org/whl/cpu torch
mkdir -p "$HOME/.local/bin"
# An account that has a real uv keeps it: `uv run` works there as well.
if [ ! -e "$HOME/.local/bin/uv" ] || grep -q "Stand-in for uv on Kabré" "$HOME/.local/bin/uv"; then
    install -m 755 jobs/kabre/uv-standin "$HOME/.local/bin/uv"
else
    echo "keeping the existing $HOME/.local/bin/uv"
fi
export PATH="$HOME/.local/bin:$PATH"
if ! grep -q "python-hpc-course" "$HOME/.bashrc" 2>/dev/null; then
    printf '\n# python-hpc-course: per-user tools (course-hpc, pytest, uv stand-in)\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "$HOME/.bashrc"
fi

echo "== Jupyter kernel"
course_home="${COURSE_HOME:-$(pwd)}"
course-hpc install-kernel --name course --display-name "Course (Python4HPC)" \
    --env "NUMBA_CACHE_DIR=$course_home/cache/numba" "CUPY_CACHE_DIR=$course_home/cache/cupy" \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "== checks"
course-hpc env
# GPU tests are deselected: CuPy imports on CPU nodes here but has no device.
uv run pytest -q -p no:cacheprovider tests -m "not gpu" 2>&1 | tail -n 1
echo "== $(date -Is) done. In JupyterLab, choose the kernel 'Course (Python4HPC)' (reload the page if it is not listed)."
