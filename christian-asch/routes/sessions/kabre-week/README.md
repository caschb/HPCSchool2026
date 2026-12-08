# Cuatro sesiones de dos horas (Kabré, Google Colab o su propia máquina)

Cuatro sesiones de una escuela de una semana cuyas demás sesiones imparten
otras personas. Cada una es autocontenida: primero la teoría (diapositivas o
las secciones conceptuales de la propia lección) y luego la práctica en un
cuaderno con un ejercicio con verificación.

| Sesión | Cuándo | Resultado |
|---|---|---|
| 1. Computación intranodo, teoría y Numba | lunes 11:00-13:00 | un paso de calor compilado y paralelo, y un barrido de hilos que muestra dónde deja de escalar |
| 2. Computación acelerada, teoría y JAX | martes 08:30-10:30 | un solucionador compilado con jit con una comparación CPU/GPU validada, y un parámetro ajustado por diferenciación automática |
| 3. Dask y PyTorch | miércoles 11:00-13:00 | un barrido de hiperparámetros de un clasificador de PyTorch, verificado, con trabajadores de Dask y una elección medida del tamaño de las tareas |
| 4. Visualización científica (Seaborn, HoloViews) | jueves 11:00-13:00 | una figura estadística cuya banda está nombrada, y una vista interactiva exportada con su procedencia |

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

**Sesión 3 - miércoles: Dask y PyTorch** (11:00-13:00)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-13:00 | 120 | Dask y PyTorch: grafos de tareas y un barrido de hiperparámetros con trabajadores en Slurm | [`06-dask`](../../../units/06-dask/README.md): Grafos de tareas, bloques y cuándo basta un arreglo de trabajos; Un clúster local y el tamaño de una tarea; Un barrido de hiperparámetros con trabajadores en Slurm; Comparar, rendir cuentas de los recursos y limpiar |

**La sesión 3 se trabaja en Google Colab**: `colab/06-dask.ipynb`, subido a
Colab con el entorno de ejecución por defecto (CPU; no hace falta GPU). Colab
ya trae PyTorch, y la primera celda instala Dask. Con las 2 CPU de Colab, la
sección 3 corre con trabajadores locales; el barrido completo tarda uno o
dos minutos. Quien imparte puede mostrar los trabajadores en Slurm desde
Kabré.

La lección sigue funcionando en Kabré, para quien quiera probar los
trabajadores en Slurm después: actualice el repositorio
(`cd ~/HPCSchool2026 && git pull`) y vuelva a ejecutar
`christian-asch/00-setup-kabre.ipynb`, que ahora también instala PyTorch
para CPU (cerca de 1 GB en el directorio personal; un minuto más).

**Sesión 4 - jueves: Visualización científica (Seaborn, HoloViews)** (11:00-13:00)

| Hora | Min | Actividad | Material |
|---|---:|---|---|
| 11:00-11:30 | 30 | Gráficos estadísticos con Seaborn | [`07-seaborn`](../../../units/07-seaborn/README.md): Tablas en formato largo y distribuciones; Las estimaciones y lo que significan sus bandas; Múltiplos pequeños con ejes compartidos |
| 11:30-13:00 | 90 | Visualización científica con HoloViz | [`08-holoviz`](../../../units/08-holoviz/README.md): Principios para graficar; Vistas de hvPlot y HoloViews; Datashader: agregar y luego dibujar; Exploración interactiva con Panel; Exportar una figura que alguien pueda reproducir |

Enseñanza y práctica: 480 min.

## Teoría

Las sesiones 1 y 2 abren con diapositivas: la presentación de *conceptos de
CPU* (núcleos, cachés, procesos e hilos, el GIL, la ley de Amdahl, el muro
de la memoria; 16 cuadros) y la de *conceptos de GPU* (modelo de ejecución,
kernels y warps, memoria y transferencias, precisión; 15 cuadros). Están en
`slides/02-cpu.pdf` y `slides/03-gpu.pdf`. Las sesiones 3 y 4 no tienen
diapositivas: la teoría es la primera sección de cada cuaderno (grafos de
tareas y planificadores; tablas en formato largo y principios para
graficar), y se enseña desde el cuaderno.

## Antes de las sesiones

| Dónde | Preparación |
|---|---|
| Kabré | Cada participante clona el repositorio de la escuela en `~/HPCSchool2026` y, en `christian-asch/`, ejecuta `00-setup-kabre.ipynb` una sola vez (unos cinco minutos; instala Dask, PyTorch para CPU, Seaborn y los paquetes de HoloViz junto al entorno `Python4HPC` del sitio, que ya tiene Numba, CuPy y JAX). Kernel: *Course (Python4HPC)*. Vea el README de este directorio. |
| Google Colab | Nada por adelantado. Cada lección tiene una copia en `colab/` cuya primera celda descarga el curso e instala lo que falta. |
| Su propia máquina | Con `git` y uv instalados, clone el repositorio y ejecute `uv sync --python 3.12 --extra sessions --extra local` en `christian-asch/` (agregue `--extra gpu` en Linux con una GPU NVIDIA). Kernel: *Python 3 (ipykernel)*. Vea el README de este directorio. |

Sesiones de Jupyter en Kabré, que conviene iniciar diez minutos antes de
cada sesión:

| Sesión | Cola | Núcleos | Memoria | Horas |
|---|---|---|---|---|
| 1 | `kura` | 8 | 16 GB | 3 |
| 2 | `nukwa-l40s` o `nukwa-v100` | 4 | 16 GB | 3 |
| 3 | `kura` (opcional: la sesión 3 se trabaja en Colab) | 4 | 16 GB | 3 |
| 4 | `kura` | 2 | 8 GB | 3 |

## Cuando los recursos de Kabré no alcanzan

La decisión se puede tomar por sesión y por participante; las lecciones son
los mismos archivos.

| Sesión | Recurso de Kabré que se puede agotar | En Colab | En su propia máquina |
|---|---|---|---|
| 1 | 8 CPU por participante en `kura` | Funciona, con 2 CPU: las tablas de hilos llegan solo a 2 hilos. Muestre las salidas con 8 núcleos guardadas en los cuadernos de Kabré y los registros de referencia de un nodo exclusivo que trae `02-cpu-threads`. | Funciona; las tablas de hilos llegan hasta los núcleos de la máquina. |
| 2 | GPU: 7 nodos L40S y 4 V100, compartidas por todas las personas cuyo trabajo cae en un nodo | Funciona en el entorno gratuito con T4; float64 es lento en una T4, como en la L40S. Un reparto razonable: participantes en parejas en Kabré y el resto en Colab. | Con una GPU NVIDIA en Linux (`--extra gpu`), todo funciona. Sin ella, `04-jax-basics` y `05-jax-autodiff` corren en la CPU y `03-gpu-concepts` no corre. |
| 3 | trabajos de trabajadores: 2 por participante, de 4 núcleos cada uno, además de la sesión de Jupyter | Las secciones 1 y 2 son iguales (Colab ya trae PyTorch). La sección 3 corre con 2 trabajadores locales en lugar de trabajos de Slurm; el barrido tarda más. Demuestre el clúster con trabajadores en Slurm desde la sesión de Kabré de quien imparte. | Igual que en Colab: trabajadores locales, uno por núcleo hasta cuatro. |
| 4 | poco (1-2 CPU por participante) | Funciona. | Funciona. |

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
- Sesión 3: las preguntas finales de `units/06-dask/lesson.ipynb`, incluida
  la de si el barrido pudo haber sido un arreglo de trabajos de Slurm; un
  barrido más fino alrededor del mejor modelo, con varias semillas por
  configuración.
- Sesión 4: el conjunto de datos `large` en la sección 3 de `08-holoviz`; el
  explorador de Panel `units/08-holoviz/supplied/explorer.py`, que también
  se puede servir como aplicación web (el comando está al inicio del
  archivo).
