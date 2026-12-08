#!/bin/bash
# Prepare a Google Colab runtime for the session: the course package, what its
# `sessions` extra lists beyond Colab's own packages, and a `uv` stand-in so the
# lessons' `uv run <command>` lines work in a `!` cell. The first cell of every
# notebook in colab/ runs this; a few seconds to a minute. It also downloads
# MNIST, the handwritten digits the lessons train on.
#
#     bash scripts/setup-colab.sh
#
# Colab already has PyTorch and a JAX built for its GPU, so their versions are
# pinned while installing: pip must not replace them.
set -eu
cd "$(dirname "$0")/.."
[ -f pyproject.toml ] && [ -d units ] || { echo "error: $(pwd) is not the course directory" >&2; exit 2; }
[ -f .colab-ready ] && exit 0

mkdir -p cache
python3 -m pip list --format=freeze 2>/dev/null \
    | grep -iE '^(jax|jaxlib|jax-cuda[0-9a-z_-]*|ml[-_]dtypes|torch|triton|numpy|nvidia-[a-z0-9-]+)==' \
    > cache/site-constraints.txt || true
python3 -m pip install --quiet --constraint cache/site-constraints.txt --editable ".[sessions]"

# Colab ships the real uv, which would build a second environment from the
# lock file (several GB) on the first `uv run`. The stand-in goes to a
# directory the notebooks put first on PATH; the system uv is left alone.
mkdir -p .colab/bin
cat > .colab/bin/uv <<'STANDIN'
#!/bin/bash
# Stand-in for uv on Colab: `uv run [uv options] <command>` runs <command> in
# Colab's own Python, from the course directory.
set -eu
if [ "${1:-}" != run ]; then
    echo "uv stand-in: only 'uv run <command>' works here" >&2
    exit 2
fi
shift
while [ $# -gt 0 ] && [ "${1#--}" != "$1" ]; do
    case "$1" in --project | --python | --with | --group | --directory) shift ;; esac
    shift
done
cd "$(dirname "$0")/../.."
exec "$@"
STANDIN
chmod +x .colab/bin/uv
echo "downloading MNIST (11 MB)"
COURSE_HOME="$(pwd)" python3 -m course_dl.cli data
touch .colab-ready
echo "course ready in $(pwd)"
