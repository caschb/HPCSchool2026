# Source this near the top of your own Slurm batch script on Kabré, submitted
# from this directory:
#
#     source jobs/kabre/course-env.sh
#
# It sizes every thread pool from the allocation and loads the environment
# that jobs/kabre/setup-ondemand.sh prepared. Nothing in the lessons depends
# on this file.

export COURSE_SITE=kabre

# CuPy and Numba compile kernels once and cache them; same place as the
# "Course (Python4HPC)" Jupyter kernel uses.
course_home="${COURSE_HOME:-$PWD}"
export CUPY_CACHE_DIR="$course_home/cache/cupy"
export NUMBA_CACHE_DIR="$course_home/cache/numba"
unset course_home

# GPUs are shared between jobs on a Kabré node. JAX would otherwise reserve
# 75% of the GPU's memory at start-up, starving everyone else on the node.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# One thread pool size for every library, from the allocation (not the node).
threads="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$threads" NUMBA_NUM_THREADS="$threads"
export OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" POLARS_MAX_THREADS="$threads"
unset threads

# A PYTHONPATH from the login environment (some setups point it at node-local
# directories) would put foreign packages ahead of the course environment's.
unset PYTHONPATH

# The site Python4HPC environment plus the per-user installs of
# setup-ondemand.sh (course-hpc and the uv stand-in in ~/.local/bin).
export PATH="$HOME/.local/bin:$PATH"
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load mamba/Python4HPC
