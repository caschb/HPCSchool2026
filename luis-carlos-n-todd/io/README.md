# Scientific I/O (día 3)

HDF5 (chunks, compresión, ZFP), formatos de modelos (pickle, HDF5,
safetensors, ONNX), cuantización y GGUF, y una demo de HDF5 paralelo sobre
Lustre.

| Qué | Dónde |
|---|---|
| Presentación | `io.pdf` |
| Preparar la cuenta en Kabré (una vez) | `notebooks/00-setup-kabre.ipynb` |
| La lección, en tres secciones: 1. HDF5 y compresión (chunks, gzip, shuffle, ZFP) · 2. Formatos de modelos (pickle, HDF5, safetensors, ONNX) · 3. Cuantización por bloques y GGUF | `notebooks/01-scientific-io.ipynb` |
| HDF5 paralelo con MPI (demo del instructor) | `escribir_paralelo.py`, `kabre/hdf5-paralelo.sbatch` |
| Entorno de Kabré | `kabre/` (`setup-io.sbatch`, `registrar-kernel.sh`, `requirements-io.txt`) |

El mismo cuaderno corre en Kabré y en Google Colab. Solo usa CPU y escribe sus
archivos en `salida/`, junto al cuaderno (unos 120 MB; no se versiona). Cada
sección termina con ejercicios y, después de las dos celdas de preparación, se
puede empezar en cualquiera.

## Opción A: Kabré (Open OnDemand)

En la escuela se usa **un entorno compartido** que instala el instructor; cada
estudiante solo registra el kernel.

### Estudiantes, al inicio de la sesión

1. **Inicie Jupyter**: *Interactive Apps > Jupyter*. No necesita GPU: cualquier
   cola sirve (por ejemplo `nukwa`), 2 núcleos, 4 GB.
2. **Traiga el material** desde una terminal de JupyterLab:

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git   # si no lo tiene; si lo tiene: cd ~/HPCSchool2026 && git pull
   ```

3. **Una sola vez**, abra `HPCSchool2026/luis-carlos-n-todd/io/notebooks/00-setup-kabre.ipynb`
   (kernel *Python 3*) y ejecute su única celda. Registra el kernel en segundos
   y no ocupa cuota (solo escribe un `kernel.json`). Desde una terminal es lo
   mismo: `bash ~/HPCSchool2026/luis-carlos-n-todd/io/kabre/registrar-kernel.sh`.
4. **Abra** `01-scientific-io.ipynb` y elija el kernel **Scientific I/O
   (HPCSchool)** (recargue la página si no aparece).

### Instructor, antes de la sesión

Construya el entorno compartido (alrededor de 1 minuto, menos de 1 GB; queda en
`/data/lnavarro/hpcs/io-env`):

```bash
cd ~/HPCSchool2026/luis-carlos-n-todd/io/kabre
sbatch setup-io.sbatch
```

Corre en `nukwa-debug` (2 núcleos, 4 GB, 15 min) y deja el registro en
`io-setup-<job>.log`, con un encabezado `== paso N` por paso:

| Paso | Qué hace |
|---|---|
| 1 | `module load uv/0.11.14` |
| 2 | elige el destino: `PREFIX` (por defecto `/data/lnavarro/hpcs/io-env`) |
| 3 | pone la caché de uv en el disco local del nodo (`$TMPDIR`) y la borra al final |
| 4 | `uv python install --no-bin 3.12`, dentro de `$PREFIX/python`, para que el intérprete sea legible por todos |
| 5 | `uv venv $PREFIX/venv` |
| 6 | `uv pip install -r requirements-io.txt` |
| 7 | verifica: ZFP en HDF5 con `hdf5plugin`, safetensors, una sesión de ONNX Runtime y un GGUF `Q4_0` escrito y leído |
| 8 | `chmod -R o+rX $PREFIX` e imprime los `chmod o+x` de los directorios padre (en Kabré ya están: los usa también RAPIDS) |
| 9 | registra el kernel "Scientific I/O (HPCSchool)" para quien lo ejecutó |
| 10 | muestra el tamaño final |

### Copia propia en su `$HOME` (opcional)

```bash
cd ~/HPCSchool2026/luis-carlos-n-todd/io/kabre
sbatch --export=ALL,PREFIX=$HOME/io-env setup-io.sbatch
```

El kernel se registra solo. Para volver al entorno compartido:
`bash registrar-kernel.sh /data/lnavarro/hpcs/io-env`.

### Tiempos medidos en Kabré

2026-12-08, kernel de Kabré, nodo `nukwa-02` (2 núcleos), segundos por sección
según dónde está la carpeta `salida/` (el cuaderno completo, con el arranque del
kernel, tarda menos de un minuto):

| Sección de `01-scientific-io.ipynb` | `/home` (NFS) | `/data` (Lustre) | `$TMPDIR` (disco local) |
|---|---|---|---|
| 1. HDF5 y compresión | 15.7 | 10.1 | 9.6 |
| 2. Formatos de modelos | 3.6 | 2.9 | 2.5 |
| 3. Cuantización y GGUF | 3.7 | 2.6 | 2.4 |

Los estudiantes trabajan en `/home`, así que verán los tiempos de la primera
columna. La diferencia se nota en las celdas que escriben: guardar 32 MB sin
compresión tarda unos 420 ms en `/home` y 20-30 ms en `/data` o `$TMPDIR`, y
guardar el modelo de 7.5 MB (pickle, HDF5 o safetensors) unos 150 ms frente a
5-15 ms. Sirve como ejemplo de que el disco importa tanto como el formato.

## Opción B: Google Colab

Necesita una cuenta de Google y nada más; no hace falta GPU.

1. Abra <https://colab.research.google.com>, *Archivo > Subir cuaderno* (*File >
   Upload notebook*) y elija `notebooks/01-scientific-io.ipynb`. Colab avisa que
   no conoce el kernel `io-hpcs` y usa *Python 3*: es lo esperado.
2. Ejecute la primera celda de código: instala con `pip` lo que Colab no trae
   (`hdf5plugin`, `onnx`, `onnxruntime`, `gguf`), unos 30 segundos. No cambia el
   NumPy de Colab ni necesita clonar el repositorio.

Un entorno de Colab se borra cuando queda inactivo, con la carpeta `salida/`:
descargue el cuaderno para conservar su trabajo (*Archivo > Descargar*).

## HDF5 paralelo (solo instructor)

Los estudiantes no tienen carpetas en Lustre, así que esto se muestra como
demo. Necesita `mpi4py` y `h5py` compilado contra HDF5 paralelo; el wheel de
PyPI no trae MPI.

### Entorno (una vez, unos 3 minutos por la compilación de h5py)

```bash
module load uv/0.11.14 mpich/4.1.1 szip/2.1 hdf5/1.14.4-parallel-mpich-4.1.1
P=/data/lnavarro/hpcs/io-mpi-env
export UV_CACHE_DIR=$TMPDIR/uv-cache UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=$P/python
uv python install --no-bin 3.12
uv venv --python 3.12 --managed-python $P/venv
CC=mpicc HDF5_MPI=ON HDF5_DIR=/opt/libs/hdf5-1.14.4-parallel-mpich-4.1.1 \
    uv pip install --python $P/venv/bin/python --no-binary=h5py --no-binary=mpi4py numpy mpi4py h5py
$P/venv/bin/python -c "import h5py; print(h5py.get_config().mpi)"   # True
```

Use `hdf5/1.14.4-parallel-mpich-4.1.1`, no la 1.14.6: la `libhdf5.so` de la
1.14.6 usa szip sin declararlo y la compilación de h5py falla con
`undefined symbol: SZ_encoder_enabled`. La 1.14.4 necesita el módulo
`szip/2.1` cargado también al ejecutar.

### Medición

```bash
cd ~/HPCSchool2026/luis-carlos-n-todd/io/kabre
sbatch hdf5-paralelo.sbatch
```

8 procesos (2 nodos × 4, cola `nukwa-wide`, la única de nukwa que acepta 2
nodos) escriben 1 GB en un solo archivo, en carpetas con
`lfs setstripe -c 1`, `-c 4` y `-c 8` (`-S 4M`), por filas y por columnas, con
y sin `dset.collective`. El lanzador es `srun --mpi=pmi2`.

Resultado del 2026-12-08 (`nukwa-00` y `nukwa-02`, `/data`, mediana de 3
repeticiones, GB/s; tarda unos 5 minutos):

| Patrón | Modo | `-c 1` | `-c 4` | `-c 8` |
|---|---|---|---|---|
| por filas | colectivo | 1.59 | 2.10 | 1.89 |
| por filas | independiente | 1.15 | 1.02 | 0.97 |
| por columnas | colectivo | 0.55 | 0.90 | 0.77 |
| por columnas | independiente | **0.03** | 0.12 | 0.15 |

Lo que muestra (diapositiva 21):

- **Por columnas**, cada proceso escribe 8 KB por fila: 16 384 escrituras
  pequeñas por proceso. En modo independiente van una por una (0.03-0.15 GB/s,
  hasta 33 s por archivo); con I/O colectivo, MPI-IO las junta en pocas
  escrituras grandes y el mismo archivo sale de 5 a 18 veces más rápido.
- **Por filas**, cada proceso ya escribe un bloque contiguo de 130 MB: el modo
  colectivo gana menos (1.5-2×).
- **Striping**: pasar de 1 a 4 OSTs ayuda (de 1.6 a 2.1 GB/s por filas, y
  cuatro veces más rápido en el peor caso), pero de 4 a 8 ya no: con 8
  procesos en 2 nodos el límite es la red de los nodos, no Lustre. Los números
  varían entre corridas según la carga del sistema de archivos compartido.
