"""HDF5 paralelo: varios procesos MPI escriben en un solo archivo.

Pendiente de probar en el clúster. Requiere h5py con soporte MPI (ver README).
Ejecutar con: srun uv run python escribir_paralelo.py
"""
from mpi4py import MPI
import h5py
import numpy as np

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

filas_por_proc = 1000
columnas = 1000

with h5py.File("paralelo.h5", "w", driver="mpio", comm=comm) as f:
    # Colectivo: TODOS los procesos crean el dataset con la misma forma
    dset = f.create_dataset("datos", (size * filas_por_proc, columnas), dtype="f8")
    f.attrs["procesos"] = size

    # Cada proceso escribe su bloque de filas (su hyperslab)
    ini = rank * filas_por_proc
    bloque = np.full((filas_por_proc, columnas), rank, dtype="f8")

    with dset.collective:          # I/O colectivo vía MPI-IO
        dset[ini:ini + filas_por_proc, :] = bloque

if rank == 0:
    print(f"{size} procesos escribieron en un solo archivo")
