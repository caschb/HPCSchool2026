# Optimización de hiperparámetros con Optuna, sin engañarse

Buscar con Optuna los hiperparámetros de una red convolucional pequeña para CIFAR-10, entrenada en la GPU (rejilla, azar y TPE, con poda de ensayos malos), medir por qué la exactitud del mejor ensayo es optimista cuando se elige con los mismos datos con que se mide, separar entrenamiento, validación y prueba, medir en prueba una sola vez, y correr ensayos en paralelo con un almacenamiento compartido. Las imágenes, su normalización y su aumento viven en la GPU, y cada ensayo dura unos segundos en una T4.

| | |
|---|---|
| Tiempo | 120 min, con 20 min de diapositivas (`slides/06-optuna.pdf`) |
| Hardware | Una GPU NVIDIA: en Colab, el entorno con GPU T4 (el cuaderno lo pide). Sin GPU la lección corre en la CPU, con menos ensayos y más pequeños (así corre en Kabré con el PyTorch para CPU que instala el script de preparación) |
| Software | Optuna y PyTorch: en Colab la primera celda instala Optuna (PyTorch con CUDA ya está); en Kabré los instala `jobs/kabre/setup-ondemand.sh` (PyTorch para CPU); en su máquina, `uv sync --extra sessions --extra local` (PyTorch para CPU) o, con una GPU NVIDIA en Linux, `--extra gpu` en lugar de `--extra local` (PyTorch con CUDA) |
| Producto final | Un estudio de Optuna con un espacio condicional y poda, elegido con validación y medido una vez en prueba, y una medición del sesgo de elegir con los datos de prueba |

## Resultados de aprendizaje

- Distinguir parámetros de hiperparámetros y definir un espacio de búsqueda con escalas adecuadas
- Comparar la búsqueda en rejilla, al azar y con TPE con un mismo presupuesto de ensayos
- Podar ensayos malos informando la exactitud de cada época
- Explicar y medir por qué la mejor exactitud de muchos ensayos es optimista en los datos con que se eligió
- Usar un conjunto de validación (o validación cruzada) para elegir, y el conjunto de prueba una sola vez para reportar
- Repartir los ensayos de un estudio entre procesos o tareas de un arreglo de Slurm con un almacenamiento compartido

## Requisitos previos

- Funciones de Python
- Qué es entrenar una red y medir su exactitud (la sesión de PyTorch; nota puente al inicio)
- Nada de PyTorch: el entrenamiento viene hecho en `course_hpc.cifar`

No hace falta ningún archivo producido por otra unidad: el código inicial y los datos (CIFAR-10, 163 MB, que la lección descarga) están en esta carpeta y en el paquete del curso.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Hiperparámetros, y tres conjuntos de datos | 15 | básico | `#splits` |
| Un estudio de Optuna: rejilla, azar y TPE | 25 | básico | `#samplers` |
| El peligro: elegir con los mismos datos con que se mide | 20 | básico | `#selection-bias` |
| Poda de ensayos malos, y el ejercicio | 25 | básico | `#pruning` |
| Una sola medición en el conjunto de prueba | 5 | básico | `#final-test` |
| Ensayos en paralelo con un almacenamiento compartido | 10 | intermedio | `#parallel` |
| Reto (opcional): la mejor búsqueda con un presupuesto de tiempo | si sobra tiempo | intermedio | `#challenge` |

## Ejercicios

| Ejercicio | Nivel | Sección | Dónde se escribe | Respuesta de referencia |
|---|---|---|---|---|
| Una búsqueda que no se engaña a sí misma | mínimo | `pruning` | una celda de `lesson.ipynb` | `solutions/tuning.py` |
| La mejor búsqueda con un presupuesto de tiempo | reto, opcional | `challenge` | una celda de `lesson.ipynb` | `solutions/challenge.py` (una de muchas posibles) |

El ejercicio se escribe en una celda del cuaderno, y la celda siguiente lo verifica (`course_hpc.hpo_checks.check_tuning`); no hay archivos que editar. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/06-optuna` las verifica con las mismas comprobaciones.
