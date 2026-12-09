"""HDF5 paralelo: varios procesos MPI escriben en un solo archivo.

Requiere h5py compilado con MPI (ver README, sección «HDF5 paralelo»).
En Kabré: sbatch kabre/hdf5-paralelo.sbatch (mide todas las combinaciones).

    srun python escribir_paralelo.py                      # 1000x1000 por proceso
    srun python escribir_paralelo.py datos.h5 --filas 16384 --independiente
    srun python escribir_paralelo.py datos.h5 --por-columnas

Por filas, cada proceso escribe un bloque contiguo. Por columnas, cada proceso
escribe un pedazo de cada fila: muchas escrituras pequeñas y no contiguas, el
caso en que el I/O colectivo (two-phase I/O) más ayuda.
"""
import argparse

from mpi4py import MPI
import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("ruta", nargs="?", default="paralelo.h5")
p.add_argument("--filas", type=int, default=1000, help="filas por proceso")
p.add_argument("--columnas", type=int, default=1000, help="columnas por proceso")
p.add_argument("--independiente", action="store_true", help="sin I/O colectivo")
p.add_argument("--por-columnas", action="store_true", help="cada proceso escribe un bloque de columnas")
args = p.parse_args()

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

filas_por_proc, columnas = args.filas, args.columnas
bloque = np.full((filas_por_proc, columnas), rank, dtype="f8")

comm.Barrier()
t0 = MPI.Wtime()
with h5py.File(args.ruta, "w", driver="mpio", comm=comm) as f:
    # Colectivo: TODOS los procesos crean el dataset con la misma forma
    if args.por_columnas:
        dset = f.create_dataset("datos", (filas_por_proc, size * columnas), dtype="f8")
        sel = np.s_[:, rank * columnas:(rank + 1) * columnas]
    else:
        dset = f.create_dataset("datos", (size * filas_por_proc, columnas), dtype="f8")
        sel = np.s_[rank * filas_por_proc:(rank + 1) * filas_por_proc, :]
    f.attrs["procesos"] = size

    # Cada proceso escribe su bloque (su hyperslab)
    if args.independiente:
        dset[sel] = bloque
    else:
        with dset.collective:          # I/O colectivo vía MPI-IO
            dset[sel] = bloque
comm.Barrier()
t = MPI.Wtime() - t0

if rank == 0:
    gb = size * bloque.nbytes / 1e9
    patron = "columnas" if args.por_columnas else "filas"
    modo = "independiente" if args.independiente else "colectivo"
    print(f"{size} procesos escribieron en un solo archivo: {gb:.2f} GB en {t:.2f} s "
          f"= {gb / t:.2f} GB/s  (por {patron}, {modo})")
