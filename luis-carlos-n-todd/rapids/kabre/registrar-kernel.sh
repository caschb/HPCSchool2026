#!/bin/bash
# Registra el kernel de Jupyter "RAPIDS (HPCSchool)" usando un entorno RAPIDS ya
# instalado (por defecto, el compartido de la escuela). Tarda segundos, no
# necesita GPU ni cola y no ocupa cuota (solo un archivo kernel.json).
#
#     bash registrar-kernel.sh                      # entorno compartido
#     bash registrar-kernel.sh $HOME/rapids-env     # su copia propia
set -euo pipefail
PREFIX="${1:-/data/lnavarro/hpcs/rapids-env}"
PY="$PREFIX/venv/bin/python"
if [ ! -x "$PY" ] || ! "$PY" -c "import ipykernel" 2>/dev/null; then
    echo "error: no puedo usar el entorno en $PREFIX (no existe o no tengo permiso de lectura)." >&2
    echo "Avise al instructor, o instale su propia copia: sbatch --export=ALL,PREFIX=\$HOME/rapids-env setup-rapids.sbatch" >&2
    exit 1
fi
"$PY" -m ipykernel install --user --name rapids-hpcs --display-name "RAPIDS (HPCSchool)" \
    --env KVIKIO_COMPAT_MODE ON  # sin esto, cuDF deja un cufile.log en cada directorio
echo "Listo. Recargue JupyterLab y elija el kernel 'RAPIDS (HPCSchool)'."
