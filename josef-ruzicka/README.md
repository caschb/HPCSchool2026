# PyTorch y Flax: una sesión de dos horas (Kabré, Google Colab o su propia máquina)

Material para la sesión *PyTorch y Flax* de la Escuela de HPC de Costa Rica
2026 (martes 8 de diciembre, 11:00-13:00). Se entrena una red neuronal que
reconoce dígitos escritos a mano (MNIST), primero con PyTorch y después con
Flax, y se comparan los tiempos de las dos en la misma máquina. No hace falta
experiencia previa en aprendizaje profundo: cada cuaderno explica todo paso a
paso, y los ejercicios son líneas por completar con una verificación
inmediata.

| Lección | Qué se hace |
|---|---|
| `units/01-pytorch/lesson.ipynb` | tensores, autograd, un modelo `nn.Module`, el ciclo de entrenamiento, y medir bien en la GPU (4 ejercicios) |
| `units/02-flax/lesson.ipynb` | el mismo clasificador con JAX y Flax NNX, el paso de entrenamiento compilado, y la comparación con PyTorch (3 ejercicios) |
| `units/03-extra/lesson.ipynb` | **opcional**, si sobra tiempo: una red convolucional en PyTorch y la matriz de confusión (3 ejercicios) |
| `units/04-mpi/lesson.ipynb` | MPI con Python (mpi4py), para la sesión de memoria distribuida: mensajes, operaciones colectivas y el `Allreduce` con el que se entrena en varias GPU (3 ejercicios, 30 min, sin GPU) |

## En resumen: qué abrir

| Dónde trabaja | Abra este archivo | Kernel |
|---|---|---|
| **Kabré** (Open OnDemand) | `HPCSchool2026/josef-ruzicka/units/01-pytorch/lesson.ipynb` | *DL (PyTorch y Flax)* |
| **Google Colab** | `colab/01-pytorch.ipynb`, subido a Colab | el de Colab (con GPU T4) |
| **Su computadora** | `units/01-pytorch/lesson.ipynb` | el Python de la carpeta `.venv` |

Después, lo mismo con `02-flax`, y si le sobra tiempo, con `03-extra`. **La carpeta `colab/` es solo para Google
Colab**: en Kabré o en su computadora, use siempre `units/` (el cuaderno de
`colab/` se detiene con un aviso si lo abre fuera de Colab).

Cada forma de trabajo necesita una preparación que se hace **una sola vez,
antes de la clase** (en Kabré, además, se repite un paso al inicio de cada
sesión de Jupyter); se describe abajo. Si algo falla en Kabré durante la
clase, Colab es el plan B: no necesita instalar nada.

## Cómo funcionan los cuadernos

- Ejecute las celdas **en orden, de arriba abajo** (`Shift+Enter`). La
  primera celda de código imprime en qué máquina corre (GPU o CPU).
- Cada ejercicio viene después de un ejemplo resuelto del mismo tipo.
  En su celda hay líneas marcadas `# TODO`: reemplace el `...` de cada una
  por el código que pide el comentario. La celda siguiente lo verifica:
  - «correcto»: siga adelante;
  - «incompleto», con una pista: corrija y vuelva a ejecutar **las dos celdas** (la del
    ejercicio y la de la verificación).
- Bajo cada ejercicio hay dos secciones plegadas, **Pista** y
  **Solución**: ábralas solo si se queda atascado.
- Las celdas que usan un ejercicio avisan si todavía no lo ha completado.
- `02-flax` compara sus tiempos con los que dejó `01-pytorch` en
  `results/pytorch.jsonl`. Esa comparación solo vale **en la misma máquina**:
  ejecute las dos lecciones en la misma sesión de Kabré, en el mismo entorno
  de Colab o en la misma computadora (el cuaderno lo comprueba).

El texto, los comentarios y los mensajes están en español; los nombres en el
código, en inglés, como en la documentación de PyTorch y Flax.

## Opción A: Kabré (Open OnDemand)

### Una sola vez, antes de la clase

1. **Inicie Jupyter** en <https://kabre.cenat.ac.cr> (Open OnDemand):
   *Interactive Apps > Jupyter*, cola `nukwa-l40s` (o `nukwa-v100`),
   4 núcleos, 16 GB de memoria, 3 horas. Espere a que diga *Running* y pulse
   *Connect to Jupyter*.
2. **Obtenga el repositorio**: en JupyterLab, *File > New > Terminal*, y
   ejecute

   ```bash
   cd ~ && git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git
   ```

   El material queda en `~/HPCSchool2026/josef-ruzicka`. (Si ya lo tenía,
   actualícelo con `cd ~/HPCSchool2026 && git pull`.)
3. **Prepare su cuenta**: en el panel de archivos abra
   `HPCSchool2026/josef-ruzicka/00-setup-kabre.ipynb` y ejecute su celda, o
   en la terminal:

   ```bash
   cd ~/HPCSchool2026/josef-ruzicka && bash jobs/kabre/setup-ondemand.sh
   ```

   Construye un entorno con PyTorch, JAX, Flax y Optax para la GPU (descarga
   unos 4 GB, tarda unos minutos), lo registra como el kernel
   **DL (PyTorch y Flax)** y descarga los datos de MNIST. Termina con
   `done`. El entorno ocupa unos 6 GB y por eso no va en su directorio
   personal (10 GB) sino en `/tmp/$USER/python-dl-course` del nodo con GPU.
   Ese `/tmp` es local al nodo y la próxima sesión puede tocarle en otro, así
   que **repita este paso al inicio de cada sesión de Jupyter** (si el nodo ya
   tiene el entorno, termina rápido).

   Si quien imparte la sesión ya construyó un entorno compartido, use ese en
   lugar de descargar (es casi instantáneo):

   ```bash
   cd ~/HPCSchool2026/josef-ruzicka && COURSE_VENV=<carpeta que le indiquen>/venv bash jobs/kabre/setup-ondemand.sh
   ```

### Durante la clase

1. Inicie Jupyter como en el paso 1 (hágalo unos minutos antes: a veces la
   cola tarda).
2. Ejecute `00-setup-kabre.ipynb` como en el paso 3 de la preparación: el
   entorno vive en el `/tmp` del nodo y esta sesión puede estar en otro.
3. En el panel de archivos, abra
   `HPCSchool2026/josef-ruzicka/units/01-pytorch/lesson.ipynb`.
4. Arriba a la derecha debe decir **DL (PyTorch y Flax)**; si dice otra
   cosa, haga clic ahí y elíjalo (si no aparece, recargue la página).
5. Ejecute la primera celda de código: debe decir `dispositivo: cuda` y el nombre
   de la GPU. Siga el cuaderno.
6. Al terminar, abra `units/02-flax/lesson.ipynb`, con el mismo kernel y **en
   la misma sesión de Jupyter**.

La GPU es compartida entre varias personas: los tiempos varían según quién
más la use, y por eso las lecciones reportan la mediana de varias
repeticiones.

## Opción B: Google Colab

Necesita una cuenta de Google y nada más; no hay preparación previa.

### Durante la clase

1. Descargue el cuaderno: en el repositorio
   <https://gitlab.com/CNCA_CeNAT/HPCSchool2026>, entre a
   `josef-ruzicka/colab/`, abra `01-pytorch.ipynb` y use el botón de
   descarga (*Download*).
2. Abra <https://colab.research.google.com>, *Archivo > Subir cuaderno*
   (*File > Upload notebook*) y elija el archivo descargado.
3. *Entorno de ejecución > Cambiar tipo de entorno de ejecución > GPU T4*
   (*Runtime > Change runtime type > T4 GPU*), y *Guardar*.
4. Ejecute la primera celda de código. Clona el repositorio en la máquina de
   Colab, instala lo que falta (Flax, Optax) y descarga MNIST: cerca de un
   minuto. Si Colab advierte que el cuaderno no es de Google, elija
   *Ejecutar de todos modos*.
5. Siga el cuaderno. Para `02-flax`, repita con `colab/02-flax.ipynb` **en
   la misma sesión de Colab** (si la sesión se reinició en medio, vuelva a
   ejecutar `01-pytorch` antes de comparar).

Diferencias con Kabré: la T4 es más pequeña y antigua que una L40S, así que
los tiempos serán otros; y la máquina de Colab se borra al cerrar la
sesión: descargue (*Archivo > Descargar*) lo que quiera conservar.

## Opción C: su propia computadora

Necesita `git` y [uv](https://docs.astral.sh/uv/getting-started/installation/).
Funciona en Linux, macOS y Windows; sin una GPU NVIDIA en Linux, las
lecciones corren en la CPU (más lento, con modelos igual de buenos).

### Una sola vez, antes de la clase

1. **Obtenga el repositorio y entre a esta carpeta:**

   ```bash
   git clone https://gitlab.com/CNCA_CeNAT/HPCSchool2026.git
   cd HPCSchool2026/josef-ruzicka
   ```

2. **Instale el entorno** (uv instala Python 3.12 y los paquetes en la
   carpeta `.venv` de este directorio; PyTorch y JAX pesan cientos de MB):

   ```bash
   uv sync --python 3.12 --extra sessions --extra local
   ```

   En Linux con una GPU NVIDIA y un controlador reciente (versión 580 o
   posterior), agregue `--extra gpu` para que JAX también use la GPU.
3. **Descargue MNIST** (11 MB):

   ```bash
   uv run course-dl data
   ```

### Durante la clase

- **Con JupyterLab:** en esta carpeta ejecute `uv run jupyter lab`, abra
  `units/01-pytorch/lesson.ipynb` y, si se le pide un kernel, elija
  *Python 3 (ipykernel)* (es el de `.venv`).
- **Con VS Code:** abra la carpeta `josef-ruzicka` (no la carpeta del
  repositorio completo), abra `units/01-pytorch/lesson.ipynb`, pulse
  *Select Kernel* arriba a la derecha > *Python Environments* y elija el que
  está en `.venv`. Si no aparece, *Select Another Kernel > Python
  Environments > Enter interpreter path* y escriba
  `.venv/Scripts/python.exe` (Windows) o `.venv/bin/python` (Linux, macOS).

Después, `units/02-flax/lesson.ipynb` con el mismo kernel.

Para una versión rápida de las lecciones (menos datos y épocas; útil para
comprobar que todo funciona), defina la variable de entorno
`COURSE_DL_QUICK=1` antes de iniciar Jupyter.

## Qué hay en este directorio

| Qué | Dónde |
|---|---|
| Las lecciones | `units/<lección>/lesson.ipynb` (y un `README.md` con sus secciones) |
| Las mismas lecciones para Colab | `colab/<lección>.ipynb` (`01-pytorch`, `02-flax`, `03-extra`, `04-mpi`) |
| Preparación de Kabré | `00-setup-kabre.ipynb`, `jobs/kabre/` |
| Código de apoyo (datos, verificaciones de los ejercicios, mediciones) | `src/course_dl/` |
| Diapositivas | `slides/pytorch-flax.pdf` |
| Agenda de la sesión | [`routes/sessions/pytorch-flax/README.md`](routes/sessions/pytorch-flax/README.md) |
| Referencias | [`docs/references.md`](docs/references.md) |

Las mediciones quedan en `results/` y los datos en `cache/`; git ignora las
dos carpetas.

## Créditos

Las lecciones se basan en la documentación oficial de PyTorch, JAX y Flax y
en los cuadernos de Phillip Lippe para el curso de aprendizaje profundo de la
Universidad de Ámsterdam (licencia MIT); la estructura y parte del código de
apoyo provienen del material de Christian Asch para esta escuela. MNIST es de
Yann LeCun, Corinna Cortes y Christopher Burges. Vea [`NOTICE.md`](NOTICE.md).
