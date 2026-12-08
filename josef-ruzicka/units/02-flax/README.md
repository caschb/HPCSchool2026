# Flax: el mismo clasificador sobre JAX

El mismo clasificador de dígitos (MNIST) de `01-pytorch`, ahora con JAX y
Flax NNX: derivar con `jax.grad`, escribir el modelo, compilar el paso de
entrenamiento con `nnx.jit`, y comparar los tiempos con los de PyTorch en la
misma máquina.

| | |
|---|---|
| Cuaderno | `lesson.ipynb` (en Colab: `colab/02-flax.ipynb`) |
| Tiempo | 45 min |
| Hardware | una GPU NVIDIA si hay (en Kabré, `nukwa-l40s` o `nukwa-v100`); también corre en la CPU |
| Producto final | el mismo clasificador entrenado en Flax, una medición (`results/flax.jsonl`) y su comparación con PyTorch |

## Requisitos previos

Haber hecho `01-pytorch` **en la misma máquina** (la comparación usa sus
mediciones). De JAX basta lo visto en la sesión anterior; el cuaderno
recuerda lo necesario.

## Secciones

| Sección | Min | Qué se aprende |
|---|---:|---|
| 1. Los mismos datos | 1 | |
| 2. Derivar con JAX | 6 | funciones puras, `jax.grad` frente a `backward()` |
| 3. Un modelo en Flax NNX | 6 | `nnx.Module`, `nnx.Linear`, `rngs` |
| 4. El paso de entrenamiento compilado | 10 | `nnx.value_and_grad`, `nnx.Optimizer`, `@nnx.jit` |
| 5. Qué se compila, y cuándo | 6 | la primera llamada compila; formas nuevas recompilan |
| 6. Medir y comparar con PyTorch | 10 | la misma medición, la misma máquina, cómo redactar la conclusión |
| 7. Resumen | | PyTorch y Flax lado a lado |

## Ejercicios

| Ejercicio | Sección | Qué se completa |
|---|---|---|
| 1. Descenso de gradiente con `jax.grad` | 2 | la derivada con `jax.grad` |
| 2. La red con una capa oculta | 3 | la segunda capa `nnx.Linear` y su uso en `__call__` |
| 3. El paso de entrenamiento | 4 | `nnx.value_and_grad` y `optimizer.update` |
| Para explorar (opcional) | 6 | medir con lotes de 1024 en las dos bibliotecas |

Variable de entorno: `COURSE_DL_QUICK=1` usa menos datos y épocas para
comprobar rápido que todo corre.
