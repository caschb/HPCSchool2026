#!/bin/bash
# Registra el kernel de Jupyter "Scientific I/O (HPCSchool)" usando un entorno
# ya instalado (por defecto, el compartido de la escuela). Tarda segundos, no
# necesita cola y no ocupa cuota (solo un archivo kernel.json).
#
#     bash registrar-kernel.sh                  # entorno compartido
#     bash registrar-kernel.sh $HOME/io-env     # su copia propia
set -euo pipefail
PREFIX="${1:-/data/lnavarro/hpcs/io-env}"
PY="$PREFIX/venv/bin/python"
if [ ! -x "$PY" ] || ! "$PY" -c "import ipykernel" 2>/dev/null; then
    echo "error: no puedo usar el entorno en $PREFIX (no existe o no tengo permiso de lectura)." >&2
    echo "Avise al instructor, o instale su propia copia: sbatch --export=ALL,PREFIX=\$HOME/io-env setup-io.sbatch" >&2
    exit 1
fi
"$PY" -m ipykernel install --user --name io-hpcs --display-name "Scientific I/O (HPCSchool)"
echo "Listo. Recargue JupyterLab y elija el kernel 'Scientific I/O (HPCSchool)'."
