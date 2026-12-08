# Dask y PyTorch: un barrido de hiperparámetros con trabajadores en Slurm

Construir y ejecutar grafos de tareas, medir cómo el tamaño de la tarea decide si conviene la planificación en paralelo, entrenar con trabajadores iniciados como trabajos de Slurm un barrido verificado de clasificadores de MNIST en PyTorch (tamaño de la capa oculta por tasa de aprendizaje) y rendir cuentas de los recursos retenidos antes de limpiar; comparar con un arreglo de trabajos. Todo corre en la CPU: cada modelo se entrena en un núcleo.

| | |
|---|---|
| Tiempo | 120 min |
| Hardware | En Kabré, una sesión de Jupyter en kura con 4 o más núcleos y permiso para iniciar trabajos de trabajadores en kura. En otros lugares los sustituyen trabajadores locales |
| Software | PyTorch para CPU: en Kabré lo instala `jobs/kabre/setup-ondemand.sh`, en Colab ya está, en su máquina lo instala `uv sync --extra local` |
| Producto final | Un barrido de hiperparámetros distribuido, completo y verificado por muestreo, con una justificación medida del tamaño de sus tareas |

## Resultados de aprendizaje

- Describir grafos de tareas, planificadores y trabajadores, y cuándo un arreglo de trabajos es la mejor herramienta
- Elegir el tamaño de una tarea a partir del costo de planificación medido
- Enviar a los trabajadores funciones importables y configuraciones pequeñas, no los datos
- Elegir procesos o hilos por trabajador según el GIL, sin sobresuscribir los núcleos
- Ejecutar un barrido de hiperparámetros verificado con trabajadores en Slurm configurados desde el perfil de sitio
- Rendir cuentas de los recursos que retienen los trabajadores y liberarlos

## Requisitos previos

- Funciones de Python
- Tareas independientes frente a cómputos acoplados (nota puente al inicio)
- Nada de PyTorch: el entrenamiento viene hecho en `course_hpc.mnist` (es el clasificador de la sesión de PyTorch)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Grafos de tareas, bloques y cuándo basta un arreglo de trabajos | 20 | básico | `#task-graphs` |
| Un clúster local y el tamaño de una tarea | 25 | básico | `#local-graph` |
| Un barrido de hiperparámetros con trabajadores en Slurm | 50 | básico | `#slurm-sweep` |
| Comparar, rendir cuentas de los recursos y limpiar | 25 | básico | `#compare-and-cleanup` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Un barrido en bloques | mínimo | `local-graph` | `exercises/sweep.py` | `solutions/sweep.py` |

Verifique su trabajo con `uv run pytest units/06-dask --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/06-dask` las verifica.
