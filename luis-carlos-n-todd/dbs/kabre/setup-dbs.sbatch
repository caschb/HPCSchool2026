#!/bin/bash
#SBATCH --job-name=dbs-setup
#SBATCH --partition=nukwa-v100
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=dbs-setup-%j.log
#
# Crea el entorno del día 4 (DuckDB, VSS, Lance, LanceDB, embeddinggemma-2 con
# sentence-transformers, Optuna) con uv, paso a paso, y registra el kernel de
# Jupyter "Bases de datos (HPCSchool)". Corre en un nodo con GPU para verificar
# los embeddings. Unos 5 minutos.
#
#   Entorno compartido (instructor, una vez):
#     sbatch setup-dbs.sbatch
#   Copia propia en su $HOME (ocupa unos 6 GB, por PyTorch con CUDA):
#     sbatch --export=ALL,PREFIX=$HOME/dbs-env setup-dbs.sbatch
#
# El registro queda en dbs-setup-<job>.log, en el directorio desde donde
# ejecutó sbatch.
set -euo pipefail
paso() { echo; echo "== paso $1: $2 ($(date +%T))"; }

# Directorio de este script (Slurm ejecuta una copia, así que se usa el
# directorio de envío).
KABRE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f "$KABRE_DIR/requirements-dbs.txt" ] || KABRE_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$KABRE_DIR/requirements-dbs.txt" ] || {
    echo "error: no encuentro requirements-dbs.txt; ejecute sbatch desde luis-carlos-n-todd/dbs/kabre" >&2
    exit 2
}

paso 1 "cargar uv"
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load uv/0.11.14
uv --version

paso 2 "destino del entorno"
PREFIX="${PREFIX:-/data/lnavarro/hpcs/dbs-env}"
MODELO="${MODELO:-/data/lnavarro/hpcs/modelos/embeddinggemma-2}"
echo "PREFIX=$PREFIX"
echo "MODELO=$MODELO"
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

paso 6 "PyTorch con CUDA 12.6 (soporta la V100 y el driver 570 de nukwa)"
# Los wheels de PyPI traen CUDA 13: piden driver >= 580 y ya no soportan la V100.
# torchvision lo exige el procesador de embeddinggemma-2, aunque solo se use texto.
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu126 \
    "torch==2.14.1" "torchvision==0.29.*"

paso 7 "instalar los demás paquetes"
uv pip install --python "$PY" -r "$KABRE_DIR/requirements-dbs.txt"

paso 8 "verificar: DuckDB + VSS + lance, LanceDB y embeddings en la GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
cd "${TMPDIR:-/tmp}"
MODELO="$MODELO" "$PY" - <<'PYCODE'
import os, tempfile
from importlib.metadata import version
import duckdb, lancedb, numpy as np, pyarrow as pa, torch
from duckdb_extensions import import_extension

for m in ("torch duckdb lancedb pylance pyarrow sentence-transformers transformers "
          "langchain-text-splitters pypdf optuna numpy pandas").split():
    print(f"{m:<26}", version(m))
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

d = tempfile.mkdtemp()
rng = np.random.default_rng(0)
X = rng.standard_normal((2000, 64)).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
tabla = pa.table({"id": np.arange(2000, dtype=np.int32),
                  "v": pa.FixedSizeListArray.from_arrays(pa.array(X.ravel()), 64)})

# Extensiones desde las ruedas de PyPI (no necesitan internet), en un directorio temporal
# para no chocar con las que ya estén instaladas en ~/.duckdb.
con = duckdb.connect()
con.sql(f"SET extension_directory = '{d}/ext'")
for e in ("vss", "lance"):
    import_extension(e, con=con)
    con.sql(f"LOAD {e}")
con.sql("CREATE TABLE t AS SELECT * FROM tabla")
con.sql("CREATE INDEX i ON t USING HNSW (v) WITH (metric = 'cosine')")
sql = "SELECT id FROM t ORDER BY array_cosine_distance(v, ?::FLOAT[64]) LIMIT 1"
assert "HNSW_INDEX_SCAN" in con.execute("EXPLAIN " + sql, [X[7]]).fetchall()[0][1].upper().replace(" ", "_")
assert con.execute(sql, [X[7]]).fetchall()[0][0] == 7
con.sql(f"COPY (SELECT * FROM t) TO '{d}/t.lance' (FORMAT lance, MODE 'overwrite')")
r = con.execute(f"SELECT id FROM lance_vector_search('{d}/t.lance', 'v', ?::FLOAT[64], k = 1)", [X[7]]).fetchall()
assert r[0][0] == 7

tbl = lancedb.connect(f"{d}/ldb").create_table("t", data=tabla)
assert tbl.search(X[7], vector_column_name="v").limit(1).to_pandas().id[0] == 7

# embeddinggemma-2, solo texto
from sentence_transformers import SentenceTransformer
dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
m = SentenceTransformer(os.environ["MODELO"], device=dispositivo,
                        model_kwargs={"torch_dtype": torch.float32},
                        config_kwargs={"vision_config": None, "audio_config": None})
q = m.encode_query(["¿Qué proponen sobre seguridad ciudadana?"], normalize_embeddings=True)
D = m.encode_document(["Más policías en los barrios.", "Turismo rural comunitario."], normalize_embeddings=True)
assert q.shape == (1, 768) and (q @ D.T)[0, 0] > (q @ D.T)[0, 1]
print("verificación: DuckDB + VSS + lance, LanceDB y embeddinggemma-2 funcionan")
PYCODE

paso 9 "permisos de lectura"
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

paso 10 "registrar el kernel de Jupyter para $USER"
"$PY" -m ipykernel install --user --name dbs-hpcs --display-name "Bases de datos (HPCSchool)"

paso 11 "listo"
du -sh "$PREFIX"
echo "En JupyterLab (sesión en nukwa-v100 o nukwa-l40s) elija el kernel 'Bases de datos (HPCSchool)'."
echo "Otras personas registran el kernel con: bash registrar-kernel.sh $PREFIX"
