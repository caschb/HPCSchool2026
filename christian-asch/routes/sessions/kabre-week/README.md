# Cuatro sesiones de dos horas (Kabré, Google Colab o su propia máquina)

Cuatro sesiones de una escuela de una semana cuyas demás sesiones imparten
otras personas. Cada una es autocontenida: primero la teoría (diapositivas o
las secciones conceptuales de la propia lección) y luego la práctica en un
cuaderno con un ejercicio con verificación.

| Sesión | Cuándo | Resultado |
|---|---|---|
| 1. Computación intranodo, teoría y Numba | lunes 11:00-13:00 | un paso de calor compilado y paralelo, y un barrido de hilos que muestra dónde deja de escalar |
| 2. Computación acelerada, teoría y JAX | martes 08:30-10:30 | un solucionador compilado con jit con una comparación CPU/GPU validada, y un parámetro ajustado por diferenciación automática |
| 3. Optimización de hiperparámetros con Optuna | miércoles 11:00-13:00 | un estudio de Optuna sobre una red convolucional de PyTorch para CIFAR-10, en la GPU, elegido con validación y medido una vez en prueba, y una medición de cuánto engaña elegir con los datos de prueba |
| 4. Visualización: contar una historia con datos | jueves 11:00-13:00 | una Gran Idea escrita en una oración, y una figura explicativa hecha a partir de ella: limpia, con un solo foco y con un título que dice el mensaje |

## Público y requisitos previos

Personas que usan Python y NumPy (`docs/numpy-refresher.md`). Ninguna sesión
supone otra: cada lección empieza con una nota puente que dice qué usa (el
ejemplo de difusión de calor, cómo se reportan los tiempos, los datos
sintéticos de estaciones meteorológicas) y trae su propio código inicial y
sus datos de referencia.

## Agenda

**Sesión 1 - lunes: Computación intranodo, teoría y Numba** (11:00-13:00)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-11:25 | 25 | Teoría (diapositivas): núcleos y cachés, procesos e hilos, qué limita la velocidad en paralelo | `slides/02-cpu.pdf` |
| 11:25-12:10 | 45 | Compilar ciclos con Numba, en serie y en paralelo | [`01-cpu-numba`](../../../units/01-cpu-numba/README.md): Compilar un ciclo con numba.njit; Compilación frente a régimen estacionario; Un ciclo paralelo con prange |
| 12:10-12:55 | 45 | Hilos, núcleos y sobresuscripción | [`02-cpu-threads`](../../../units/02-cpu-threads/README.md): Qué le da su asignación y qué suponen las bibliotecas; Sobresuscripción; Los hilos de Python y el GIL; Un barrido de hilos con registros |
| 12:55-13:00 | 5 | Discusión: ¿dónde dejó de escalar, y por qué? |  |

**Sesión 2 - martes: Computación acelerada, teoría y JAX** (08:30-10:30)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 08:30-08:50 | 20 | Teoría (diapositivas): cómo ejecuta trabajo una GPU, kernels y warps, memoria y transferencias | `slides/03-gpu.pdf` |
| 08:50-09:15 | 25 | Cómo ejecuta trabajo una GPU y cuánto cuesta llevarle los datos | [`03-gpu-concepts`](../../../units/03-gpu-concepts/README.md): Muchos trabajadores lentos, lanzados desde la CPU; La memoria del dispositivo y el costo de llegar a ella; La precisión también es una decisión de hardware |
| 09:15-10:05 | 50 | JAX: arreglos, jit y vmap | [`04-jax-basics`](../../../units/04-jax-basics/README.md): Arreglos de JAX y jit; vmap: lotes sin escribir ciclos; Una comparación CPU/GPU validada |
| 10:05-10:30 | 25 | Diferenciación automática y el ajuste de un parámetro | [`05-jax-autodiff`](../../../units/05-jax-autodiff/README.md): Derivadas de programas; Ajustar un coeficiente de difusión a una observación |

Al terminar el cuaderno de CuPy, presente [Simulación científica con JAX](../../../slides/04-jax.pdf) como introducción a los dos cuadernos de JAX.

**Sesión 3 - miércoles: Optimización de hiperparámetros con Optuna** (11:00-13:00)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-11:20 | 20 | Teoría (diapositivas): hiperparámetros, rejilla, azar y TPE, poda, y por qué no se ajusta contra el conjunto de prueba | [`slides/06-optuna.pdf`](../../../slides/06-optuna.pdf) |
| 11:20-13:00 | 100 | Optuna sobre una red convolucional para CIFAR-10, en la GPU | [`06-optuna`](../../../units/06-optuna/README.md): Hiperparámetros, y tres conjuntos de datos; Un estudio de Optuna: rejilla, azar y TPE; El peligro: elegir con los mismos datos con que se mide; Poda de ensayos malos, y el ejercicio; Una sola medición en el conjunto de prueba; Ensayos en paralelo con un almacenamiento compartido |

**La sesión 3 se trabaja en Google Colab**: `colab/06-optuna.ipynb`, subido a
Colab con una **GPU T4** (el cuaderno la pide al abrirse; si no, *Entorno de
ejecución > Cambiar tipo de entorno de ejecución > GPU T4*). Colab ya trae
PyTorch, y la primera celda instala Optuna; la lección descarga CIFAR-10
(163 MB) la primera vez. Cada ensayo entrena unos segundos en la GPU; los
estudios del cuaderno suman unos 10 minutos de cómputo en una T4, repartidos
entre las secciones. Sin GPU, la lección corre en la CPU con menos ensayos y
más pequeños.

La lección también funciona en Kabré: actualice el repositorio
(`cd ~/HPCSchool2026 && git pull`) y vuelva a ejecutar
`christian-asch/00-setup-kabre.ipynb`, que instala Optuna y PyTorch para CPU
(cerca de 1 GB en el directorio personal): en una sesión de `kura` la lección
corre en su versión reducida, en la CPU. La sección 6 muestra cómo repartir
los ensayos de un estudio en un arreglo de trabajos de Slurm con una GPU por
tarea; eso necesita un PyTorch con CUDA, que el script de preparación no
instala.

**Sesión 4 - jueves: Visualización: contar una historia con datos** (11:00-13:00)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-11:15 | 15 | Lea las dos líneas y compruebe la comparación de 2019 y 2024 | [Caso de Costa Rica](../../../units/07-visualization/README.md) |
| 11:15-11:30 | 15 | Reconstruya el balance de 2024 y escriba su Gran Idea | Cascada |
| 11:30-11:50 | 20 | Dibuje, rotule y pruebe dos formas de responder a la comisión | Taller en parejas |
| 11:50-12:05 | 15 | Revise la figura de líneas y pruebe su lectura | Figura para la comisión |
| 12:05-12:10 | 5 | Pausa | |
| 12:10-12:25 | 15 | Ensaye la presentación y conteste la pregunta sobre 2025 | Tres títulos |
| 12:25-12:55 | 30 | Compare la generación térmica de 2024 con otro año y revise la figura con un par | Encargo individual |
| 12:55-13:00 | 5 | Comparta dos comparaciones | Cierre |

**La sesión 4 se trabaja en Google Colab**: `colab/07-visualization.ipynb`,
con el entorno por defecto (sin GPU). Usa Matplotlib y pandas, que Colab ya
trae, y sus datos (dos archivos CSV pequeños) vienen en el repositorio: no
descarga nada más. El ejercicio se escribe en una celda del cuaderno y la
celda siguiente lo revisa. La lección también funciona en Kabré y en su
propia máquina, sin cambios.

El caso sigue el enfoque del capítulo 8 de *Storytelling with Data*, de
Cole Nussbaumer Knaflic, con datos de Costa Rica. Toda la sesión se trabaja
en el cuaderno.

Enseñanza y práctica: 480 min.

## Teoría

Las sesiones 1, 2 y 3 abren con diapositivas: la presentación de *conceptos
de CPU* (núcleos, cachés, procesos e hilos, el GIL, la ley de Amdahl, el muro
de la memoria; 16 cuadros), la de *conceptos de GPU* (modelo de ejecución,
kernels y warps, memoria y transferencias, precisión; 15 cuadros) y la de
*optimización de hiperparámetros* (espacios de búsqueda, rejilla, azar y TPE,
poda, el sesgo de elegir con los datos de prueba, validación cruzada,
ensayos en paralelo). Están en `slides/02-cpu.pdf`, `slides/03-gpu.pdf` y
`slides/06-optuna.pdf` (fuente Beamer `slides/06-optuna.tex`). La sesión 4
no tiene diapositivas: la teoría (las seis lecciones del libro *Storytelling
with Data*) está repartida en las secciones de su cuaderno, y se enseña
desde ahí, con las figuras a la vista.

## Antes de las sesiones

| Dónde | Preparación |
|---|---|
| Kabré | Cada participante clona el repositorio de la escuela en `~/HPCSchool2026` y, en `christian-asch/`, ejecuta `00-setup-kabre.ipynb` una sola vez (unos cinco minutos; instala Optuna, PyTorch para CPU y los paquetes de HoloViz junto al entorno `Python4HPC` del sitio, que ya tiene Numba, CuPy y JAX). Kernel: *Course (Python4HPC)*. Vea el README de este directorio. |
| Google Colab | Nada por adelantado. Cada lección tiene una copia en `colab/` cuya primera celda descarga el curso e instala lo que falta. |
| Su propia máquina | Con `git` y uv instalados, clone el repositorio y ejecute `uv sync --python 3.12 --extra sessions --extra local` en `christian-asch/` (en Linux con una GPU NVIDIA, cambie `--extra local` por `--extra gpu`). Kernel: *Python 3 (ipykernel)*. Vea el README de este directorio. |

Sesiones de Jupyter en Kabré, que conviene iniciar diez minutos antes de
cada sesión:

| Sesión | Cola | Núcleos | Memoria | Horas |
|---|---|---|---|---|
| 1 | `kura` | 8 | 16 GB | 3 |
| 2 | `nukwa-l40s` o `nukwa-v100` | 4 | 16 GB | 3 |
| 3 | `kura` (opcional: la sesión 3 se trabaja en Colab) | 4 | 8 GB | 3 |
| 4 | `kura` (opcional: la sesión 4 se trabaja en Colab) | 2 | 8 GB | 3 |

## Cuando los recursos de Kabré no alcanzan

La decisión se puede tomar por sesión y por participante; las lecciones son
los mismos archivos.

| Sesión | Recurso de Kabré que se puede agotar | En Colab | En su propia máquina |
|---|---|---|---|
| 1 | 8 CPU por participante en `kura` | Funciona, con 2 CPU: las tablas de hilos llegan solo a 2 hilos. Muestre las salidas con 8 núcleos guardadas en los cuadernos de Kabré y los registros de referencia de un nodo exclusivo que trae `02-cpu-threads`. | Funciona; las tablas de hilos llegan hasta los núcleos de la máquina. |
| 2 | GPU: 7 nodos L40S y 4 V100, compartidas por todas las personas cuyo trabajo cae en un nodo | Funciona en el entorno gratuito con T4; float64 es lento en una T4, como en la L40S. Un reparto razonable: participantes en parejas en Kabré y el resto en Colab. | Con una GPU NVIDIA en Linux (`--extra gpu`), todo funciona. Sin ella, `04-jax-basics` y `05-jax-autodiff` corren en la CPU y `03-gpu-concepts` no corre. |
| 3 | poco: una sesión de Jupyter de 4 núcleos por participante (2 bastan); la lección corre ahí en la CPU, reducida | Funciona con una GPU T4 (es la plataforma principal de esta sesión). La sección 6 corre 2 procesos que comparten esa GPU. | Funciona; la sección 6 usa hasta 4 procesos. |
| 4 | poco (1-2 CPU por participante) | Funciona, sin GPU (es la plataforma principal de esta sesión). | Funciona. |

## Hardware y condiciones de la entrega

Las GPU de Kabré se comparten entre los trabajos de un nodo: indique que las
mediciones se tomaron ahí. Ninguna sesión se ha probado antes con
participantes.

## Para seguir por su cuenta

Todo lo que se nombra aquí está en este directorio.

- Sesión 1: los ejercicios de práctica a los que quizá no llegue el tiempo
  de clase, el paso paralelo y la reducción paralela en
  `units/01-cpu-numba/exercises/kernels.py` y el barrido de hilos en
  `units/02-cpu-threads/exercises/sweep.py`. Compare su propio barrido con
  los registros de un nodo exclusivo,
  `units/02-cpu-threads/reference/heat-threads-kura.jsonl`.
- Sesión 2: el ejercicio de `vmap` en
  `units/04-jax-basics/exercises/jax_heat.py`; la comparación CPU/GPU de
  `04-jax-basics` en otra GPU (`colab/04-jax-basics.ipynb` en una T4).
- Sesión 3: las preguntas finales de `units/06-optuna/lesson.ipynb`,
  incluida la medición del sesgo con los ensayos de TPE; un estudio con
  varias semillas por configuración (el promedio como objetivo), o con
  validación cruzada; el arreglo de trabajos de Slurm de la sección 6 en
  Kabré.
- Sesión 4: el material opcional de `units/07-visualization/lesson.ipynb`;
  el libro en que se basa la lección; y la unidad
  `units/08-holoviz` (90 minutos, con su copia en `colab/08-holoviz.ipynb`):
  figuras interactivas con hvPlot y HoloViews, millones de puntos con
  Datashader, un explorador de Panel y figuras exportadas con su
  procedencia.
