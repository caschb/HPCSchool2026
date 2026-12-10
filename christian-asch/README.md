# Python para HPC: cuatro sesiones (Kabré, Google Colab o su propia máquina)

Material para cuatro sesiones de dos horas, cada una con lecciones en
cuadernos que incluyen teoría, práctica y un ejercicio con verificación:

| Sesión | Lecciones, en orden |
|---|---|
| 1. Computación intranodo, teoría y Numba (lunes 11:00-13:00) | `units/01-cpu-numba`, `units/02-cpu-threads` |
| 2. Computación acelerada, teoría y JAX (martes 08:30-10:30) | `units/03-gpu-concepts`, `units/04-jax-basics`, `units/05-jax-autodiff` |
| 3. Optimización de hiperparámetros con Optuna (miércoles 11:00-13:00) | `units/06-optuna` |
| 4. Visualización: contar una historia con datos (jueves 11:00-13:00) | `units/07-visualization` |

Agenda y preparación:
[`routes/sessions/kabre-week/README.md`](routes/sessions/kabre-week/README.md).

| Qué | Dónde |
|---|---|
| Lecciones (cuaderno, ejercicios, verificaciones) | `units/<unidad>/`, una carpeta por lección |
| Las mismas lecciones para Google Colab | `colab/<unidad>.ipynb` |
| Código compartido (paso de calor, utilidades de medición, datos sintéticos, el clasificador de CIFAR-10 de la sesión 3) | `src/course_hpc/` |
| Diapositivas de las sesiones 1 y 2 | `slides/02-cpu.pdf`, `slides/03-gpu.pdf` |
| Introducción a JAX, después del cuaderno de CuPy | [PDF](slides/04-jax.pdf), [fuente Beamer](slides/04-jax.tex) |
| Diapositivas de la sesión 3, optimización de hiperparámetros | [PDF](slides/06-optuna.pdf), [fuente Beamer](slides/06-optuna.tex) |
| Para seguir después de la sesión 4: figuras interactivas y millones de puntos con HoloViz | `units/08-holoviz` |
| Repaso de NumPy | [`docs/numpy-refresher.md`](docs/numpy-refresher.md) |

Hay tres formas de ejecutar las lecciones; elija una por sesión:

| Opción | Úsela cuando | Preparación |
|---|---|---|
| [A: Kabré](#opción-a-kabré-open-ondemand) | tiene cuenta en Kabré; es la única donde los ensayos de la sesión 3 pueden repartirse en trabajos de Slurm | una vez, unos cinco minutos |
| [B: Google Colab](#opción-b-google-colab) | no consigue una sesión en Kabré, o no quiere instalar nada | cerca de un minuto por cuaderno |
| [C: su propia máquina](#opción-c-su-propia-máquina) | quiere conservar su trabajo y seguir después de la escuela | una vez, unos minutos |

El texto de las lecciones está en español. Los nombres en el código, los
mensajes que imprimen los programas y las salidas guardadas en los cuadernos
están en inglés.

## Opción A: Kabré (Open OnDemand)

Todo corre en JupyterLab mediante Open OnDemand, con el entorno `Python4HPC`
del clúster.

1. **Inicie Jupyter**: *Interactive Apps > Jupyter*, 3 horas, con la cola y
   los núcleos de la sesión:

   | Sesión | Cola | Núcleos | Memoria |
   |---|---|---|---|
   | 1 | `kura` | 8 | 16 GB |
   | 2 | `nukwa-l40s` (o `nukwa-v100`) | 4 | 16 GB |
   | 3 | `kura` | 4 | 8 GB |
   | 4 | `kura` | 2 | 8 GB |

2. **Obtenga el repositorio de la escuela**, una sola vez: en una terminal de
   JupyterLab,

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git
   ```

   Este material queda entonces en `~/HPCSchool2026/christian-asch`. Para
   recibir cambios posteriores (las soluciones, después de cada sesión),
   ejecute `git pull` en `~/HPCSchool2026`.
3. **Prepare su cuenta, una sola vez**: abra
   `HPCSchool2026/christian-asch/00-setup-kabre.ipynb` y ejecute su celda
   (unos cuatro minutos), o en una terminal:

   ```bash
   cd ~/HPCSchool2026/christian-asch && bash jobs/kabre/setup-ondemand.sh
   ```

4. **Abra una lección** (primero `units/01-cpu-numba/lesson.ipynb`) y elija
   el kernel **Course (Python4HPC)** en el menú de kernels (recargue la
   página si no aparece). Su primera celda imprime las CPU o la GPU que
   tiene su sesión.

Desde una terminal en `~/HPCSchool2026/christian-asch`, los comandos de las
lecciones funcionan tal como están escritos:
`uv run pytest units/01-cpu-numba --target exercises` verifica su trabajo.
(En Kabré `uv run` es un sustituto pequeño que ejecuta el comando en el
entorno Python4HPC.) Los datos generados, los resultados y las cachés quedan
dentro de este directorio (`datasets/generated/`, `results/`, `cache/`); git
los ignora.

## Opción B: Google Colab

Necesita una cuenta de Google y nada más.

1. Abra <https://colab.research.google.com>, *Archivo > Subir cuaderno* (*File > Upload notebook*), y
   elija el archivo de la lección en la carpeta `colab/` de este directorio
   (`colab/01-cpu-numba.ipynb`, ...).
2. Para las sesiones 2 y 3: *Entorno de ejecución > Cambiar tipo de entorno de
   ejecución > GPU T4* (*Runtime > Change runtime type > T4 GPU*). El
   cuaderno de la sesión 3 lo pide al abrirse.
3. Ejecute la primera celda de código. Clona el repositorio de la escuela en
   la máquina de Colab e instala los paquetes que faltan (cerca de un
   minuto); luego la lección corre como en Kabré.
4. Edite los archivos de los ejercicios en el panel *Archivos*
   (`HPCSchool2026/christian-asch/units/<unidad>/exercises/`); la última
   celda de cada cuaderno los verifica. En las sesiones 3 y 4 el ejercicio
   se escribe en una celda del cuaderno y la celda siguiente lo revisa: no
   hay archivos que editar.

Diferencias con Kabré: una máquina gratuita de Colab tiene 2 CPU, así que
las tablas de hilos llegan solo a 2 hilos, y los ensayos en paralelo de la
sesión 3 comparten una sola GPU; la máquina y sus ediciones
desaparecen cuando el entorno se recicla, así que descargue lo que quiera
conservar.

## Opción C: su propia máquina

Use esta opción si prefiere trabajar en su computadora, durante la escuela o
después. Necesita `git` y [uv](https://docs.astral.sh/uv/); uv instala
Python 3.12 y todos los paquetes en una carpeta `.venv` dentro de este
directorio, sin tocar el resto de su sistema.

1. **Obtenga el repositorio de la escuela**, una sola vez:

   ```bash
   git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git
   cd HPCSchool2026/christian-asch
   ```

2. **Instale el entorno**, una sola vez (unos minutos; la lista de paquetes
   está en `pyproject.toml`):

   ```bash
   uv sync --python 3.12 --extra sessions --extra local
   ```

   En Linux con una GPU NVIDIA, cambie `--extra local` por `--extra gpu`:
   instala CuPy y las versiones de JAX y PyTorch para CUDA (cerca de 9 GB
   en total). Las dos opciones se excluyen: uv rechaza el comando si recibe
   ambas. Sin `gpu`, las lecciones de JAX y PyTorch corren en la CPU y
   `03-gpu-concepts` no corre; para esa lección use Kabré o Colab.
3. **Inicie JupyterLab** en este directorio:

   ```bash
   uv run jupyter lab
   ```

4. **Abra una lección** (primero `units/01-cpu-numba/lesson.ipynb`) y,
   cuando se le pida un kernel, elija *Python 3 (ipykernel)*. Donde el texto
   de una lección dice kernel *Course (Python4HPC)*, en su máquina es este.

Los comandos de las lecciones funcionan tal como están escritos, desde una
terminal en este directorio:
`uv run pytest units/01-cpu-numba --target exercises` verifica su trabajo.

Diferencias con Kabré: las tablas de hilos llegan hasta los núcleos de su
máquina; los ensayos en paralelo de la sesión 3 son procesos locales en
lugar de trabajos de Slurm; los tiempos de GPU dependen de su tarjeta. La
sesión 3 instala PyTorch para CPU, con el que su lección corre en una versión
reducida (menos ensayos, más pequeños); para la versión completa use Colab.

El `README.md` de cada unidad lista sus secciones y ejercicios. Las
soluciones se agregan a la carpeta `solutions/` de cada unidad después de su
sesión.
