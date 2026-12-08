#!/bin/bash
#SBATCH --job-name=rapids-setup
#SBATCH --partition=nukwa-v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=rapids-setup-%j.log
#
# Crea el entorno RAPIDS de la lección (cuDF, cuML, Polars GPU) con uv, paso a
# paso, y registra el kernel de Jupyter "RAPIDS (HPCSchool)". Corre en un nodo
# con GPU para poder verificar la instalación. Unos 6 minutos.
#
#   Entorno compartido (instructor, una vez):
#     sbatch setup-rapids.sbatch
#   Copia propia en su $HOME (ocupa 6.6 GB de los 10 GB de cuota):
#     sbatch --export=ALL,PREFIX=$HOME/rapids-env setup-rapids.sbatch
#
# El registro queda en rapids-setup-<job>.log, en el directorio desde donde
# ejecutó sbatch.
set -euo pipefail
paso() { echo; echo "== paso $1: $2 ($(date +%T))"; }

# Directorio de este script (Slurm ejecuta una copia, así que se usa el
# directorio de envío).
KABRE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f "$KABRE_DIR/requirements-rapids.txt" ] || KABRE_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$KABRE_DIR/requirements-rapids.txt" ] || {
    echo "error: no encuentro requirements-rapids.txt; ejecute sbatch desde luis-carlos-n-todd/rapids/kabre" >&2
    exit 2
}

paso 1 "cargar uv"
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load uv/0.11.14
uv --version

paso 2 "destino del entorno"
PREFIX="${PREFIX:-/data/lnavarro/hpcs/rapids-env}"
echo "PREFIX=$PREFIX"
mkdir -p "$PREFIX"

paso 3 "caché de uv en el disco local del nodo (no gasta cuota de /home)"
export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache-${SLURM_JOB_ID:-$$}"
export UV_LINK_MODE=copy
trap 'rm -rf "$UV_CACHE_DIR"' EXIT
echo "UV_CACHE_DIR=$UV_CACHE_DIR"

paso 4 "Python 3.12 gestionado por uv, dentro de PREFIX"
# Un venv apunta a su intérprete base; si este quedara en el $HOME de quien
# instala, nadie más podría usar el entorno compartido.
export UV_PYTHON_INSTALL_DIR="$PREFIX/python"
uv python install --no-bin 3.12

paso 5 "crear el entorno virtual"
uv venv --clear --python 3.12 --managed-python "$PREFIX/venv"
PY="$PREFIX/venv/bin/python"

paso 6 "instalar los paquetes (unos 3.7 GiB de descarga)"
uv pip install --python "$PY" -r "$KABRE_DIR/requirements-rapids.txt"

paso 7 "verificar en la GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
"$PY" - <<'PYCODE'
import cudf, cuml, cupy as cp, polars as pl
from cuml.neighbors import KNeighborsClassifier

print("cudf", cudf.__version__, "| cuml", cuml.__version__, "| polars", pl.__version__)
gdf = cudf.DataFrame({"g": [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]})
assert gdf.groupby("g").x.sum().sort_index().to_arrow().to_pylist() == [4.0, 6.0]
q = pl.LazyFrame({"g": [0, 1, 0, 1], "x": [1.0, 2.0, 3.0, 4.0]}).group_by("g").agg(pl.col("x").sum())
out = q.collect(engine=pl.GPUEngine(executor="in-memory", raise_on_fail=True)).sort("g")
assert out["x"].to_list() == [4.0, 6.0]
X = cp.asarray([[0.0], [0.1], [1.0], [1.1]], dtype=cp.float32)
y = cp.asarray([0, 0, 1, 1], dtype=cp.int32)
pred = KNeighborsClassifier(n_neighbors=1).fit(X, y).predict(X)
assert cp.asnumpy(pred).tolist() == [0, 0, 1, 1]
print("verificación: cuDF, Polars GPU y cuML funcionan")
PYCODE

paso 8 "permisos de lectura"
case "$PREFIX" in
    "$HOME"/*) echo "entorno personal en \$HOME: no se cambian permisos" ;;
    *)
        chmod -R o+rX "$PREFIX"
        echo "PREFIX legible por todos. Para que otros lleguen a él, cada directorio padre"
        echo "necesita permiso de paso (o+x). Revise y ejecute usted, si corresponde:"
        d="$(dirname "$PREFIX")"
        while [ "$d" != / ]; do
            [ -O "$d" ] && echo "    chmod o+x $d"
            d="$(dirname "$d")"
        done
        ;;
esac

paso 9 "registrar el kernel de Jupyter para $USER"
"$PY" -m ipykernel install --user --name rapids-hpcs --display-name "RAPIDS (HPCSchool)" \
    --env KVIKIO_COMPAT_MODE ON  # sin esto, cuDF deja un cufile.log en cada directorio

paso 10 "listo"
du -sh "$PREFIX"
echo "En JupyterLab (sesión en nukwa-v100 o nukwa-l40s) elija el kernel 'RAPIDS (HPCSchool)'."
echo "Otras personas registran el kernel con: bash registrar-kernel.sh $PREFIX"
