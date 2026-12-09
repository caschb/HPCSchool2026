#!/bin/bash
#SBATCH --job-name=io-setup
#SBATCH --partition=nukwa-debug
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=io-setup-%j.log
#
# Crea el entorno de la lección de I/O científico (h5py, hdf5plugin,
# safetensors, ONNX, GGUF) con uv, paso a paso, y registra el kernel de
# Jupyter "Scientific I/O (HPCSchool)". No necesita GPU. Un par de minutos.
#
#   Entorno compartido (instructor, una vez):
#     sbatch setup-io.sbatch
#   Copia propia en su $HOME (ocupa menos de 1 GB):
#     sbatch --export=ALL,PREFIX=$HOME/io-env setup-io.sbatch
#
# El registro queda en io-setup-<job>.log, en el directorio desde donde
# ejecutó sbatch.
set -euo pipefail
paso() { echo; echo "== paso $1: $2 ($(date +%T))"; }

# Directorio de este script (Slurm ejecuta una copia, así que se usa el
# directorio de envío).
KABRE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
[ -f "$KABRE_DIR/requirements-io.txt" ] || KABRE_DIR="$(cd "$(dirname "$0")" && pwd)"
[ -f "$KABRE_DIR/requirements-io.txt" ] || {
    echo "error: no encuentro requirements-io.txt; ejecute sbatch desde luis-carlos-n-todd/io/kabre" >&2
    exit 2
}

paso 1 "cargar uv"
[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
module load uv/0.11.14
uv --version

paso 2 "destino del entorno"
PREFIX="${PREFIX:-/data/lnavarro/hpcs/io-env}"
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

paso 6 "instalar los paquetes"
uv pip install --python "$PY" -r "$KABRE_DIR/requirements-io.txt"

paso 7 "verificar: ZFP en HDF5, ONNX Runtime y GGUF Q4_0"
cd "${TMPDIR:-/tmp}"
"$PY" - <<'PYCODE'
import os, tempfile
from importlib.metadata import version
import numpy as np, h5py, hdf5plugin, gguf
import onnx, onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import save_file, load_file

for m in "numpy h5py hdf5plugin safetensors onnx onnxruntime gguf matplotlib ipykernel".split():
    print(f"{m:<12}", version(m))
print("HDF5", h5py.version.hdf5_version)

d = tempfile.mkdtemp()
rng = np.random.default_rng(0)
campo = rng.random((256, 256))

# ZFP con hdf5plugin
assert "zfp" in hdf5plugin.get_config().registered_filters, "hdf5plugin sin ZFP"
with h5py.File(f"{d}/z.h5", "w") as f:
    f.create_dataset("T", data=campo, chunks=(64, 64), **hdf5plugin.Zfp(accuracy=1e-3))
with h5py.File(f"{d}/z.h5", "r") as f:
    assert np.abs(f["T"][()] - campo).max() <= 1e-3

# safetensors
save_file({"w": campo.astype(np.float32)}, f"{d}/m.safetensors")
assert np.array_equal(load_file(f"{d}/m.safetensors")["w"], campo.astype(np.float32))

# Una sesión de ONNX Runtime
W = rng.standard_normal((8, 4), dtype=np.float32); b = np.zeros(4, np.float32)
g = helper.make_graph(
    [helper.make_node("Gemm", ["x", "W", "b"], ["y"])], "t",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 8])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 4])],
    [numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")])
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 8
onnx.checker.check_model(m); onnx.save(m, f"{d}/m.onnx")
x = rng.standard_normal((2, 8), dtype=np.float32)
y = ort.InferenceSession(f"{d}/m.onnx", providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
assert np.allclose(y, x @ W + b, atol=1e-5)

# Escribir y leer un GGUF Q4_0
QT = gguf.GGMLQuantizationType
w = (rng.standard_normal((64, 128)) * 0.05).astype(np.float32)
e = gguf.GGUFWriter(f"{d}/m.gguf", arch="mlp")
e.add_tensor("w", gguf.quants.quantize(w, QT.Q4_0), raw_dtype=QT.Q4_0)
e.write_header_to_file(); e.write_kv_data_to_file(); e.write_tensors_to_file(); e.close()
t = gguf.GGUFReader(f"{d}/m.gguf").tensors[0]
rec = gguf.quants.dequantize(t.data, t.tensor_type).reshape(w.shape)
assert t.tensor_type == QT.Q4_0 and np.abs(rec - w).max() < 0.05

print("verificación: ZFP, safetensors, ONNX Runtime y GGUF Q4_0 funcionan")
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
"$PY" -m ipykernel install --user --name io-hpcs --display-name "Scientific I/O (HPCSchool)"

paso 10 "listo"
du -sh "$PREFIX"
echo "En JupyterLab elija el kernel 'Scientific I/O (HPCSchool)'."
echo "Otras personas registran el kernel con: bash registrar-kernel.sh $PREFIX"
