# Diferenciación automática y el ajuste de un parámetro

Diferenciar programas con jax.grad, comparar con diferencias finitas, entender el costo en memoria del modo reverso a través de una simulación y ajustar un coeficiente de difusión a una observación con ruido usando gradientes a través del solucionador.

| | |
|---|---|
| Tiempo | 25 min |
| Hardware | JAX; la GPU es opcional |
| Producto final | Una función numérica diferenciada y verificada contra diferencias finitas, y un coeficiente de difusión recuperado |

## Resultados de aprendizaje

- Calcular derivadas exactas de programas numéricos con jax.grad y verificarlas contra diferencias finitas
- Explicar por qué la diferenciación automática en modo reverso a través de un ciclo de tiempo cuesta memoria proporcional a la cantidad de pasos
- Ajustar un parámetro físico por descenso de gradiente a través de una simulación, manteniéndolo en su rango válido mediante una reparametrización

## Requisitos previos

- Arreglos de JAX y jit (nota puente al inicio; se ven en 04-jax-basics)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Derivadas de programas | 10 | básico | `#grad-basics` |
| Ajustar un coeficiente de difusión a una observación | 15 | básico | `#parameter-fit` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Función de pérdida y ajuste del número de difusión con gradientes | mínimo | `parameter-fit` | `exercises/fit.py` | `solutions/fit.py` |

Verifique su trabajo con `uv run pytest units/05-jax-autodiff --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/05-jax-autodiff` las verifica.
