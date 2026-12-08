# Source this near the top of your own Slurm batch script on Kabré, submitted
# from this directory:
#
#     source jobs/kabre/course-env.sh
#
# It sizes the CPU thread pools from the allocation and activates the
# environment that jobs/kabre/setup-ondemand.sh built. Nothing in the lessons
# depends on this file.

export COURSE_SITE=kabre

# GPUs are shared between jobs on a Kabré node. JAX would otherwise reserve
# 75% of the GPU's memory at start-up, starving everyone else on the node.
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# One thread pool size for every library, from the allocation (not the node).
# PyTorch's CPU kernels use OMP_NUM_THREADS; JAX's CPU backend ignores it, so
# lessons that time the CPU also print how many CPUs the process may use.
threads="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads"
unset threads

# A PYTHONPATH from the login environment (some setups point it at node-local
# directories) would put foreign packages ahead of the course environment's.
unset PYTHONPATH

# The course environment and the uv stand-in. The environment is in node-local
# /tmp (see setup-ondemand.sh), so a job on a node that did not build it has to
# run setup-ondemand.sh first.
export PATH="$HOME/.local/bin:$PATH"
course_venv="$(cat "$HOME/.config/python-dl-course/venv" 2>/dev/null || true)"
if [ -x "$course_venv/bin/python" ]; then
    export VIRTUAL_ENV="$course_venv" PATH="$course_venv/bin:$PATH"
    course_home="$(cat "$HOME/.config/python-dl-course/home" 2>/dev/null || true)"
    [ -n "$course_home" ] && export COURSE_HOME="$course_home"
    unset course_home
else
    echo "course-env.sh: no course environment yet; run: bash jobs/kabre/setup-ondemand.sh" >&2
fi
unset course_venv
