# Cómo ejecuta trabajo una GPU y cuánto cuesta llevarle los datos

Comparar GPU y CPU en problemas crecientes para ver el costo de lanzamiento frente al rendimiento total, medir el ancho de banda de las transferencias y de la memoria del dispositivo, decidir cuándo conviene pasar el cómputo a la GPU y ver cómo difieren las tasas de float64 entre GPU.

| | |
|---|---|
| Tiempo | 25 min |
| Hardware | Una GPU NVIDIA con CuPy; en Kabré, una sesión de Jupyter en nukwa-l40s o nukwa-v100 (GPU compartida) |
| Producto final | Un cálculo del punto de equilibrio para el modelo de calor a partir de tiempos medidos de CPU, GPU y transferencia |

## Resultados de aprendizaje

- Describir host, dispositivo, kernels, hilos, warps y SM, y por qué los problemas pequeños no se benefician
- Medir el ancho de banda de las transferencias y de la memoria del dispositivo y explicar su razón
- Decidir a partir de mediciones cuándo pasar un cálculo a la GPU rinde de extremo a extremo
- Explicar por qué las tasas de float32 y float64 difieren según la GPU y para cuáles kernels importa

## Requisitos previos

- Arreglos de NumPy
- Leer una medición de tiempo con mediana y dispersión (nota puente al inicio)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Muchos trabajadores lentos, lanzados desde la CPU | 10 | básico | `#execution-model` |
| La memoria del dispositivo y el costo de llegar a ella | 10 | básico | `#memory-and-transfers` |
| La precisión también es una decisión de hardware | 5 | básico | `#precision` |
| Qué está haciendo realmente la simulación | — | básico | `#simulation-visualisation` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Pasos para el punto de equilibrio | mínimo | `memory-and-transfers` | `exercises/offload.py` | `solutions/offload.py` |

Verifique su trabajo con `uv run pytest units/03-gpu-concepts --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/03-gpu-concepts` las verifica.
