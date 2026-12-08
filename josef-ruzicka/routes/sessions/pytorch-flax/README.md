# PyTorch y Flax: una sesión de dos horas (Kabré, Google Colab o su propia máquina)

Sesión de la Escuela de HPC de Costa Rica 2026, a continuación de la sesión de
JAX. Primero una introducción con diapositivas y luego dos cuadernos en los
que se entrena el mismo clasificador de dígitos escritos a mano (MNIST),
primero con PyTorch y luego con Flax, y se comparan sus tiempos en la misma
máquina.

| Sesión | Cuándo | Resultado |
|---|---|---|
| PyTorch y Flax | martes 8 de diciembre, 11:00-13:00 | un clasificador de MNIST entrenado en PyTorch y en Flax NNX, y una comparación de tiempos que dice en qué máquina y con qué configuración se midió |

## Público y requisitos previos

Personas que usan Python y NumPy y que acaban de ver JAX. No hace falta
experiencia en aprendizaje profundo: los cuadernos lo explican todo, cada
ejercicio viene después de un ejemplo resuelto del mismo tipo y se verifica
al instante, con pistas.

## Agenda

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-11:20 | 20 | Introducción: qué es un framework de aprendizaje profundo, redes neuronales totalmente conectadas en breve, PyTorch y Flax en breve | `slides/pytorch-flax.pdf` |
| 11:20-12:05 | 45 | PyTorch: datos, tensores, autograd, `nn.Module`, el ciclo de entrenamiento, medir en la GPU | [`01-pytorch`](../../../units/01-pytorch/README.md), ejercicios 1-4 |
| 12:05-12:50 | 45 | Flax NNX: `jax.grad`, el modelo, el paso compilado, la comparación con PyTorch | [`02-flax`](../../../units/02-flax/README.md), ejercicios 1-3 |
| 12:50-13:00 | 10 | Discusión: ¿qué cambió más el tiempo, la biblioteca o el tamaño de lote? ¿cómo lo sabe? | |
| (si sobra tiempo) | 20-30 | Extra opcional: una red convolucional y la matriz de confusión | [`03-extra`](../../../units/03-extra/README.md), ejercicios 1-3 |

**Si el tiempo aprieta**, se puede saltar sin perder el hilo: en `01-pytorch`
el barrido de tamaños de lote y la parte opcional de la sección 6; en
`02-flax` la sección 5 (qué se compila) y la parte opcional de la sección 6.
No recorte los ejercicios ni la comparación al final de `02-flax`.

## Antes de la sesión

| Dónde | Preparación (una vez) | Durante la clase se abre |
|---|---|---|
| Kabré | clonar el repositorio en `~/HPCSchool2026` y ejecutar `josef-ruzicka/00-setup-kabre.ipynb` al inicio de cada sesión de Jupyter (entorno en `/tmp/$USER/python-dl-course` del nodo, kernel *DL (PyTorch y Flax)*, datos MNIST) | `units/01-pytorch/lesson.ipynb`, luego `units/02-flax/lesson.ipynb` |
| Google Colab | nada | `colab/01-pytorch.ipynb` y `colab/02-flax.ipynb`, subidos a Colab con GPU T4 |
| Su computadora | `uv sync --python 3.12 --extra sessions --extra local` y `uv run course-dl data` en `josef-ruzicka/` | `units/01-pytorch/lesson.ipynb`, luego `units/02-flax/lesson.ipynb`, kernel de `.venv` |

Los pasos exactos de cada opción están en el [README principal](../../../README.md).

Sesión de Jupyter en Kabré, que conviene iniciar diez minutos antes:

| Cola | Núcleos | Memoria | Horas |
|---|---:|---|---:|
| `nukwa-l40s` (o `nukwa-v100`) | 4 | 16 GB | 3 |

Para evitar que cada participante descargue 4 GB, quien enseña puede
construir el entorno una vez en una carpeta que todos puedan leer y dar a
los participantes el comando
`COURSE_VENV=<carpeta>/venv bash jobs/kabre/setup-ondemand.sh`.

## Para quien enseña

- Quien termine antes puede seguir con `units/03-extra/lesson.ipynb`
  (opcional, solo PyTorch): no hace falta que todos lo hagan.
- Recuerde al inicio: **en Kabré y en su computadora se abre `units/`; la
  carpeta `colab/` es solo para Colab**.
- Las dos lecciones deben correr **en la misma máquina** (la comparación de
  `02-flax` lo comprueba y se niega a comparar si no coinciden).
- La GPU de Kabré es compartida: los tiempos varían según quién más la use.
  Por eso se reporta la mediana de varias épocas.
- La comparación PyTorch/Flax no tiene un ganador garantizado: depende de la
  máquina, del tamaño del modelo y del lote. No anuncie el resultado antes
  de medir.
- Con lotes más grandes cada época tarda menos, pero la exactitud puede
  bajar (hay menos actualizaciones por época): es un punto de enseñanza, no
  un error.
