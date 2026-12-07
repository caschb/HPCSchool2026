# JAX: arreglos, jit y vmap

Usar los arreglos inmutables de JAX, compilar el modelo de calor como un solo ciclo de XLA con jit, medir correctamente el trabajo asíncrono, agrupar en lotes un estudio de parámetros con vmap y validar una comparación CPU/GPU.

| | |
|---|---|
| Tiempo | 50 min |
| Hardware | JAX; se recomienda una GPU NVIDIA (en Kabré, nukwa-l40s o nukwa-v100, GPU compartida); también corre en una CPU |
| Producto final | Un solucionador de calor compilado con jit y verificado contra la solución exacta, y una comparación de tiempos CPU/GPU validada |

## Resultados de aprendizaje

- Escribir código de arreglos con los arreglos inmutables y las actualizaciones funcionales de JAX
- Compilar un ciclo de tiempo con jit y lax.fori_loop, y explicar el trazado, los argumentos estáticos y la recompilación
- Agrupar en lotes un estudio de parámetros con vmap y explicar cuándo conviene
- Producir una comparación CPU/GPU validada y medida de forma justa

## Requisitos previos

- Arreglos de NumPy y rebanadas
- Trabajo asíncrono en la GPU y medición justa (nota puente al inicio)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Arreglos de JAX y jit | 20 | básico | `#jax-arrays-jit` |
| vmap: lotes sin escribir ciclos | 20 | básico | `#vmap` |
| Una comparación CPU/GPU validada | 10 | básico | `#cpu-gpu-comparison` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Un ciclo compilado con jit y fori_loop | mínimo | `jax-arrays-jit` | `exercises/jax_heat.py` | `solutions/jax_heat.py` |
| Un lote de coeficientes de difusión con vmap | práctica | `vmap` | `exercises/jax_heat.py` | `solutions/jax_heat.py` |

Verifique su trabajo con `uv run pytest units/04-jax-basics --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/04-jax-basics` las verifica.
