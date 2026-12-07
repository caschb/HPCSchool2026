#!/bin/bash
# Prepare a Google Colab runtime for the course: the course package, what its
# `sessions` extra lists beyond Colab's own packages, and a `uv`
# stand-in so the lessons' `uv run <command>` lines work in a `!` cell.
# The first cell of every notebook in colab/ runs this; about a minute on a
# new runtime, a few seconds afterwards.
#
#     bash scripts/setup-colab.sh
set -eu
cd "$(dirname "$0")/.."
[ -f pyproject.toml ] && [ -d units ] || { echo "error: $(pwd) is not the course directory" >&2; exit 2; }
[ -f .colab-ready ] && exit 0

python3 -m pip install --quiet --editable ".[sessions]" line_profiler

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
touch .colab-ready
echo "course ready in $(pwd)"
