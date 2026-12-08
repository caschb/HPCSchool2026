# RAPIDS: cuDF y cuML en la práctica

Una sesión de 2 horas, en grupos de 4, sobre ciencia de datos en la GPU con
[RAPIDS](https://rapids.ai): **cuDF** (DataFrames, API estilo pandas), **cuML**
(aprendizaje automático, API estilo scikit-learn) y el motor GPU de **Polars**.
La idea central: **acelerar no siempre vale la pena**, y hay que saber cuándo.

| Bloque | Min | Material |
|---|---|---|
| ¿Cuándo vale la pena la GPU? (Polars GPU) | 10 | `01-rapids-crisp-dm.ipynb`, sección 1 |
| Metodología CRISP-DM | 5 | `01-rapids-crisp-dm.ipynb`, sección 2 |
| Ejemplo de referencia: clasificación de *StudentsPerformance* con cuDF, Polars y cuML | 45 | `01-rapids-crisp-dm.ipynb`, sección 3 |
| Ejercicio principal: riesgo de depresión en universitarios, con Random Forest y una fuga de información | 50 | `02-rapids-depresion.ipynb` |
| Margen | 10 | |

En la sección 3 de la parte 1 cada grupo completa 9 `TODO` cortos (one-hot
encoding, codificación ordinal y normalización de la educación de los padres,
vectores de características, partición train/test, kNN, regresión logística,
matriz de confusión); una celda `assert` después de cada uno verifica el
resultado. El cuaderno cierra con un resumen de los conceptos. El dataset es el de `../polars-pyarrow/data/StudentsPerformance.csv`.

La parte 2 repite el pipeline con menos guía y 7 `TODO` sobre el *Student
Depression Detection Dataset* (el de `../polars-pyarrow/03-challenge.ipynb`):
columnas numéricas y categóricas, estandarización, Random Forest y la **fuga de
información de `Health_condition`** (con ella los modelos llegan a 97-99 % de
exactitud; sin ella, apenas superan la línea base de 73 %).

> **Orden de las sesiones.** `03-challenge.ipynb` pide descubrir justamente la
> variable que separa la depresión "casi perfecto". Si el challenge se hace
> después de esta lección, la parte 2 le revela la respuesta.

**Grupos de 4.** Una sola persona por grupo ejecuta en la GPU. En Kabré la GPU
de un nodo la comparten todas las sesiones que caen en él, así que menos sesiones
significa más memoria para cada una.

| Qué | Dónde |
|---|---|
| Cuaderno de la parte 1 (con `TODO`) | `01-rapids-crisp-dm.ipynb` |
| Cuaderno de la parte 2 (con `TODO`) | `02-rapids-depresion.ipynb` |
| Dataset de la parte 2 | `data/` (lo crea el cuaderno; no se versiona) |
| Figuras de conceptos (one-hot, normalización, train/test, regresión, Random Forest) | `img/` (van incrustadas en los cuadernos, así se ven también en Colab) |
| Entorno de Kabré | `kabre/` (`setup-rapids.sbatch`, `registrar-kernel.sh`, `requirements-rapids.txt`) |
| Versión resuelta | `soluciones/` (se publica después de la sesión) |

## Opción A: Kabré (Open OnDemand)

El entorno RAPIDS ocupa 6.6 GB y la cuota de `/home` es de 10 GB, así que en la
escuela se usa **un entorno compartido** que instala el instructor; cada
estudiante solo registra el kernel. Quien quiera su propia copia puede
instalarla (ver más abajo).

### Estudiantes, al inicio de la sesión

1. **Inicie Jupyter**: *Interactive Apps > Jupyter*, cola `nukwa-v100` (o
   `nukwa-l40s`), 4 núcleos, 16 GB, 3 horas.
2. **En una terminal de JupyterLab**, una sola vez:

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git   # si no lo tiene; si lo tiene: cd ~/HPCSchool2026 && git pull
   bash ~/HPCSchool2026/luis-carlos-n-todd/rapids/kabre/registrar-kernel.sh
   ```

   Tarda segundos y no ocupa cuota (solo escribe un `kernel.json`).
3. **Abra** `HPCSchool2026/luis-carlos-n-todd/rapids/01-rapids-crisp-dm.ipynb` y
   elija el kernel **RAPIDS (HPCSchool)** (recargue la página si no aparece). La
   parte 2 es `02-rapids-depresion.ipynb`, con el mismo kernel.

### Instructor, antes de la sesión

1. Construya el entorno compartido (unos 6 minutos; queda en
   `/data/lnavarro/hpcs/rapids-env`):

   ```bash
   cd ~/HPCSchool2026/luis-carlos-n-todd/rapids/kabre
   sbatch setup-rapids.sbatch
   ```

   El script hace, paso a paso y con un encabezado `== paso N` en el registro
   `rapids-setup-<job>.log`:

   | Paso | Qué hace |
   |---|---|
   | 1 | `module load uv/0.11.14` |
   | 2 | elige el destino: `PREFIX` (por defecto `/data/lnavarro/hpcs/rapids-env`) |
   | 3 | pone la caché de uv en el disco local del nodo (`$TMPDIR`), no en `/home`, y la borra al final |
   | 4 | `uv python install --no-bin 3.12`, dentro de `$PREFIX/python`, para que el intérprete sea legible por todos |
   | 5 | `uv venv $PREFIX/venv` |
   | 6 | `uv pip install -r requirements-rapids.txt` (3.7 GiB de descarga) |
   | 7 | verifica en la GPU: driver, cuDF, Polars GPU y un kNN de cuML |
   | 8 | `chmod -R o+rX $PREFIX` e imprime los `chmod o+x` que faltan en los directorios padre |
   | 9 | registra el kernel "RAPIDS (HPCSchool)" para quien lo ejecutó |
   | 10 | muestra el tamaño final |

2. Dé permiso de paso a su directorio de `/data` (el paso 8 imprime este
   comando, pero no lo ejecuta):

   ```bash
   chmod o+x /data/lnavarro
   ```

   `o+x` permite *atravesar* el directorio sin *listarlo*, pero cualquier
   subdirectorio de `/data/lnavarro` que ya tenga permisos `755` o `777` queda
   accesible para quien adivine su nombre. Revise esos permisos antes.

3. Deje una copia del dataset de la parte 2 en `/data/lnavarro/hpcs/depresion/`.
   El cuaderno la copia a `data/` y solo descarga de Kaggle si no la encuentra,
   así la clase no depende de Kaggle:

   ```bash
   mkdir -p /data/lnavarro/hpcs/depresion && cd /data/lnavarro/hpcs/depresion
   curl -sL -o d.zip https://www.kaggle.com/api/v1/datasets/download/mkhoirulmustaqim/student-depression-detection-dataset
   unzip -j d.zip '*.csv' && rm d.zip && chmod -R o+rX .
   ```

### Copia propia en su `$HOME` (opcional, 6.6 GB)

Para seguir después de la escuela, o si el entorno compartido no está
disponible:

```bash
cd ~/HPCSchool2026/luis-carlos-n-todd/rapids/kabre
sbatch --export=ALL,PREFIX=$HOME/rapids-env setup-rapids.sbatch
```

Revise antes su espacio libre (`du -sh ~`); el entorno ocupa 6.6 GB de los 10 GB
de cuota, y la caché de descarga no queda en `/home`. El kernel se registra
solo. Para volver al entorno compartido:
`bash registrar-kernel.sh /data/lnavarro/hpcs/rapids-env`.

## Opción B: Google Colab

Necesita una cuenta de Google y nada más.

1. Abra <https://colab.research.google.com>, *Archivo > Subir cuaderno* (*File >
   Upload notebook*) y elija `01-rapids-crisp-dm.ipynb`.
2. *Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4*
   (*Runtime > Change runtime type > T4 GPU*), **antes** de ejecutar nada.
3. Ejecute la primera celda de código: clona el repositorio de la escuela en
   `/content/HPCSchool2026` e instala lo que falte de RAPIDS (cuDF y cuML ya
   vienen en Colab; `cudf-polars` se instala con la misma versión). Cerca de un
   minuto. En la parte 2, la misma celda descarga el dataset de Kaggle (sin
   cuenta).

Un entorno de Colab se borra cuando queda inactivo: descargue el cuaderno para
conservar su trabajo (*Archivo > Descargar*).

## Problemas conocidos

| Síntoma | Causa y solución |
|---|---|
| `RuntimeError: ... No GPUs found on current NUMA node` al usar `collect(engine="gpu")` | El ejecutor *streaming* de `cudf-polars` 26.10 exige que el proceso corra en las CPU del nodo NUMA de la GPU (en nukwa la V100 está en el NUMA 1, CPUs 12-23). Use `pl.GPUEngine(executor="in-memory")`, como el cuaderno. |
| `pip`/`uv` instala polars 1.x aunque pidió 2.x | `cudf-polars-cu12` 26.10 solo acepta polars 1.x. El cuaderno usa API compatible con ambas. |
| ¿Usar los paquetes `-cu13`? | No en Kabré: los wheels de CUDA 13 necesitan driver ≥ 580 (nukwa tiene 570, CUDA 12.8) y CUDA 13 no soporta la V100. |
| `cudf.read_csv` lee los puntajes como `str` | El CSV escribe los números entre comillas; Polars los infiere como enteros y cuDF no. Es el TODO 1 del cuaderno. |
| La exactitud de kNN cambia entre ejecuciones | Con vectores one-hot hay muchos empates de distancia y el orden en la GPU decide cuáles entran entre los k vecinos. Explicado en la fase 5. |
| `The model you are loading originated from a newer Treelite version` en cada predicción de Random Forest | `treelite` 4.8 de Python frente al 4.7 que trae cuML 26.10. Los resultados no cambian; `requirements-rapids.txt` fija `treelite==4.7.*` y el cuaderno filtra el aviso. En un entorno ya construido: `uv pip install --python <PREFIX>/venv/bin/python "treelite==4.7.*"`. |
| `No pude descargar el dataset` (parte 2) | Ni la copia de `/data/lnavarro/hpcs/depresion/` ni Kaggle están disponibles. Descargue el CSV de la página del dataset y guárdelo como `data/Student_Depression_Dataset.csv`. |
| `out of memory` en la GPU | Otra sesión del mismo nodo usa la GPU. La segunda celda del cuaderno muestra la memoria en uso por todos; reinicie el kernel o cambie de nodo. |

## Créditos

- La sección de CRISP-DM está adaptada del material de ***MC-8851 /
  Optimización y Programación Numérica***, Profesor: **Efren Jimenez Delgado**.
- Dataset: *Students Performance in Exams* (Kaggle), el mismo de
  `../polars-pyarrow/02-polars.ipynb`.
- Lista de lo que soporta Polars en la GPU:
  <https://docs.pola.rs/user-guide/gpu-support/>.
- Dataset de la parte 2: *Student Depression Detection Dataset*
  ([Kaggle](https://www.kaggle.com/datasets/mkhoirulmustaqim/student-depression-detection-dataset)),
  el mismo de `../polars-pyarrow/03-challenge.ipynb`.
- El Random Forest de la parte 2 sigue *Machine Learning using cuML and cuDF*
  (tutorial 14 de
  [rapidsai-community/notebooks-contrib](https://github.com/rapidsai-community/notebooks-contrib/blob/18bd9fcf0e5164231ce829aadc3f21b8b34f1c05/getting_started_materials/intro_tutorials_and_guides/14_Introduction_to_Machine_Learning_using_cuML.ipynb)).
