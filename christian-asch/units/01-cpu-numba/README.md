# Compilar ciclos con Numba, en serie y en paralelo

Compilar el paso de calor con Numba, corregir su orden de acceso a memoria, separar el tiempo de compilación del tiempo en régimen estacionario y paralelizarlo con prange, incluidas una reducción y una condición de carrera.

| | |
|---|---|
| Tiempo | 45 min |
| Hardware | Cualquier máquina; 4 o más núcleos para la sección 3 (en Kabré, 8 núcleos en el formulario de Jupyter) |
| Producto final | Un paso de calor compilado y correcto, y un gráfico de tiempos que separa la compilación de la ejecución en régimen estacionario |

## Resultados de aprendizaje

- Compilar un ciclo numérico con numba.njit y verificarlo contra una referencia independiente
- Elegir un orden de ciclos que siga la disposición en memoria y medir la diferencia
- Reportar por separado el tiempo de compilación y el de régimen estacionario, y saber qué dispara una recompilación
- Paralelizar un ciclo independiente con prange, reconocer una condición de carrera y comparar reducciones paralelas con una tolerancia

## Requisitos previos

- Ciclos de Python sobre arreglos 2-D
- Leer una medición de tiempo con mediana y dispersión (nota puente al inicio de la lección)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Compilar un ciclo con numba.njit | 15 | básico | `#jit-basics` |
| Compilación frente a régimen estacionario | 10 | básico | `#compile-vs-steady` |
| Un ciclo paralelo con prange | 20 | básico | `#parallel-loop` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Compilar el paso de calor y corregir su orden de ciclos | mínimo | `jit-basics` | `exercises/kernels.py` | `solutions/kernels.py` |
| Paso paralelo y reducción paralela | práctica | `parallel-loop` | `exercises/kernels.py` | `solutions/kernels.py` |

Verifique su trabajo con `uv run pytest units/01-cpu-numba --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/01-cpu-numba` las verifica.
