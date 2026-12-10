# Bases de datos de alto rendimiento y búsqueda vectorial (día 4)

DuckDB, el índice HNSW de la extensión `vss`, el formato Lance (extensión `lance` de DuckDB) y LanceDB,
sobre embeddings de **embeddinggemma-2** de los planes de gobierno de las elecciones de 2026.


| Qué | Dónde |
|---|---|
| Preparar la cuenta en Kabré (una vez) | `notebooks/00-setup-kabre.ipynb` |
| Demo (30 min, en vivo) | `notebooks/dia4_demo.ipynb` |
| Desafío con 7 `TODO` y un `assert` después de cada uno, más Optuna y un mini-RAG opcionales | `notebooks/dia4_desafio.ipynb` |
| Versión resuelta y ejecutada | `soluciones/dia4_desafio_solucion.ipynb` (se publica después de la sesión) |
| Conjunto de evaluación (43 preguntas, 20 partidos) | `datos/evaluacion.csv` |
| Entorno de Kabré | `kabre/` (`setup-dbs.sbatch`, `registrar-kernel.sh`, `requirements-dbs.txt`) |

Los cuadernos escriben sus archivos en `salida/`, junto a cada cuaderno (no se versiona).

## Opción A: Kabré (Open OnDemand)

Un entorno compartido que instala el instructor; cada estudiante solo registra el kernel.

### Estudiantes, al inicio de la sesión

1. **Inicie Jupyter**: *Interactive Apps > Jupyter*, cola `nukwa-v100` (o `nukwa-l40s`), 4 núcleos,
   16 GB. **Una sesión con GPU por grupo**: la GPU de un nodo la comparten todas las sesiones que caen
   en él. Quien no tenga GPU puede hacer el desafío igual: los embeddings de la configuración de base
   están precalculados.
2. **Traiga el material** desde una terminal de JupyterLab:

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git   # si no lo tiene; si lo tiene: cd ~/HPCSchool2026 && git pull
   ```

3. **Una sola vez**, abra `HPCSchool2026/luis-carlos-n-todd/dbs/notebooks/00-setup-kabre.ipynb`
   (kernel *Python 3*) y ejecute su celda. Desde una terminal es lo mismo:
   `bash ~/HPCSchool2026/luis-carlos-n-todd/dbs/kabre/registrar-kernel.sh`.
4. **Abra** `dia4_demo.ipynb` o `dia4_desafio.ipynb` con el kernel **Bases de datos (HPCSchool)**.

### Instructor, antes de la sesión

1. Construya el entorno compartido (unos 6 minutos, 6.1 GB; queda en `/data/lnavarro/hpcs/dbs-env`):

   ```bash
   cd ~/HPCSchool2026/luis-carlos-n-todd/dbs/kabre
   sbatch setup-dbs.sbatch
   ```

   Corre en `nukwa-v100` y deja el registro en `dbs-setup-<job>.log`:

   | Paso | Qué hace |
   |---|---|
   | 1 | `module load uv/0.11.14` |
   | 2 | destino: `PREFIX` (por defecto `/data/lnavarro/hpcs/dbs-env`) y `MODELO` |
   | 3 | caché de uv en el disco local del nodo (`$TMPDIR`), borrada al final |
   | 4 | `uv python install --no-bin 3.12` dentro de `$PREFIX/python` |
   | 5 | `uv venv $PREFIX/venv` |
   | 6 | `torch==2.14.1` y `torchvision` desde el índice **cu126** de PyTorch |
   | 7 | `uv pip install -r requirements-dbs.txt` |
   | 8 | verifica en la GPU: HNSW y `lance` en DuckDB (extensiones desde las ruedas de PyPI), LanceDB y embeddinggemma-2 |
   | 9 | `chmod -R o+rX $PREFIX` e imprime los `chmod o+x` de los directorios padre |
   | 10 | registra el kernel "Bases de datos (HPCSchool)" |
   | 11 | muestra el tamaño final |

2. Deje en `/data/lnavarro/hpcs/` (legibles por todos, `chmod -R o+rX`):
   - `planes/`: los 20 PDF (copia de `/data/lnavarro/planes`, sin `constitucion.pdf`).
   - `modelos/embeddinggemma-2/`: el modelo, copiado de la caché de Hugging Face con `cp -rL` (1.5 GB).
     Los cuadernos lo leen de ahí y no necesitan internet ni token.
   - `dbs/cache/`: los embeddings precalculados de la configuración de base, con y sin metadatos. Se
     generan ejecutando la solución y copiando los dos `.parquet` de `soluciones/salida/cache/` que
     corresponden a `HP` y a `HP_SIN` (la clave de cada uno la imprime `clave(HP)`).

### Copia propia en su `$HOME` (opcional, 6.1 GB)

```bash
cd ~/HPCSchool2026/luis-carlos-n-todd/dbs/kabre
sbatch --export=ALL,PREFIX=$HOME/dbs-env setup-dbs.sbatch
```

La cuota de `/home` es de 10 GB: revise antes `du -sh ~`.

## Opción B: Google Colab

1. *Archivo > Subir cuaderno* y elija `notebooks/dia4_demo.ipynb` (o el desafío).
2. *Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4*, **antes** de ejecutar nada.
3. La primera celda instala DuckDB 2.0, las extensiones, LanceDB, sentence-transformers y lo demás. La
   de configuración descarga los PDF desde Google Drive (48 MB) y el modelo desde Hugging Face
   (`google/embeddinggemma-2`, Apache 2.0, sin token). El desafío baja `evaluacion.csv` de GitLab.

En la T4 no hay `bfloat16`: el modelo corre en `float32` y embeber los 20 planes tarda unos minutos por
configuración. **La ruta de Colab no se probó todavía en Colab**; sí se probó la descarga de los PDF
desde Drive.