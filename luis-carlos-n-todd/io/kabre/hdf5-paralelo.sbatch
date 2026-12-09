#!/bin/bash
#SBATCH --job-name=hdf5-paralelo
#SBATCH --partition=dribe-wide
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=hdf5-paralelo-%j.log
#
# Demo de HDF5 paralelo (solo instructor): 8 procesos MPI en 2 nodos escriben
# un archivo de 1 GB en Lustre con escribir_paralelo.py. Mide:
#   - striping: lfs setstripe -c 1, 4 y 8 (franjas de 4 MB)
#   - patrón: por filas (bloques contiguos) o por columnas (8 KB por fila)
#   - modo: I/O colectivo (dset.collective) o independiente
#
#     sbatch hdf5-paralelo.sbatch
#     sbatch --export=ALL,DESTINO=/data/$USER/otra-carpeta hdf5-paralelo.sbatch
#
# Necesita el entorno con h5py+MPI (ver README, sección «HDF5 paralelo»).
set -euo pipefail

KABRE_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPT="$KABRE_DIR/../escribir_paralelo.py"
[ -f "$SCRIPT" ] || { echo "error: ejecute sbatch desde luis-carlos-n-todd/io/kabre" >&2; exit 2; }

[ "$(type -t module)" = function ] || source /etc/profile.d/modules.sh
# hdf5/1.14.6 no declara su dependencia de libsz: se usa 1.14.4 con szip.
module load mpich/4.1.1 szip/2.1 hdf5/1.14.4-parallel-mpich-4.1.1
PY="${MPI_PREFIX:-/data/lnavarro/hpcs/io-mpi-env}/venv/bin/python"
"$PY" -c "import h5py; assert h5py.get_config().mpi, 'h5py sin MPI'"

DESTINO="${DESTINO:-/data/$USER/hpcs/paralelo}"   # debe estar en Lustre
REPS="${REPS:-3}"
FILAS=16384   # 8 procesos x 16384 x 1000 x 8 B = 1.05 GB
echo "nodos: $SLURM_JOB_NODELIST · tareas: $SLURM_NTASKS · destino: $DESTINO"

RES="$DESTINO/resultados-$SLURM_JOB_ID.tsv"
mkdir -p "$DESTINO"
printf "franjas\tpatron\tmodo\trep\tGBps\n" > "$RES"
for c in 1 4 8; do
    dir="$DESTINO/stripe-c$c"
    mkdir -p "$dir"
    lfs setstripe -c "$c" -S 4M "$dir"      # los archivos nuevos heredan el reparto
    for patron in filas columnas; do
        for modo in colectivo independiente; do
            opts=(--filas "$FILAS")
            [ "$patron" = columnas ] && opts+=(--por-columnas)
            [ "$modo" = independiente ] && opts+=(--independiente)
            for r in $(seq "$REPS"); do
                rm -f "$dir/datos.h5"
                linea=$(srun --mpi=pmi2 "$PY" "$SCRIPT" "$dir/datos.h5" "${opts[@]}")
                echo "c=$c  $linea"
                gbps=$(sed -E 's/.*= ([0-9.]+) GB\/s.*/\1/' <<< "$linea")
                printf "%s\t%s\t%s\t%s\t%s\n" "$c" "$patron" "$modo" "$r" "$gbps" >> "$RES"
            done
        done
    done
    lfs getstripe "$dir/datos.h5" | head -4
    rm -f "$dir/datos.h5"
done

echo
echo "Mediana de $REPS repeticiones (GB/s):"
"$PY" - "$RES" <<'PYCODE'
import sys, statistics as st, collections
filas = [l.rstrip("\n").split("\t") for l in open(sys.argv[1])][1:]
med = collections.defaultdict(list)
for c, patron, modo, _, g in filas:
    med[(patron, modo, c)].append(float(g))
cs = sorted({c for c, *_ in filas}, key=int)
print(f"{'patrón':<9} {'modo':<14}" + "".join(f"{'-c ' + c:>8}" for c in cs))
for patron in ("filas", "columnas"):
    for modo in ("colectivo", "independiente"):
        print(f"{patron:<9} {modo:<14}" + "".join(f"{st.median(med[(patron, modo, c)]):8.2f}" for c in cs))
PYCODE
echo "Datos crudos: $RES"
