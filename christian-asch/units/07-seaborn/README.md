# Gráficos estadísticos con Seaborn

Dibujar distribuciones, estimaciones con bandas de error y múltiplos pequeños a partir de una tabla en formato largo con Seaborn, y decidir qué significa la banda de un gráfico de líneas: dispersión de las lecturas, dispersión entre estaciones o incertidumbre de una media.

| | |
|---|---|
| Tiempo | 30 min |
| Hardware | Cualquier máquina con 1 GB de memoria libre; en Kabré, una sesión de Jupyter (Open OnDemand) con 1-2 núcleos |
| Producto final | Una figura del ciclo diario por región cuya banda es la dispersión entre estaciones, con unidades en sus ejes, verificada contra un cálculo independiente |

## Resultados de aprendizaje

- Asignar las columnas de una tabla en formato largo a x, y, hue y paneles con las funciones de nivel de ejes y de nivel de figura de Seaborn
- Mostrar una distribución en lugar de solo su media, y elegir entre las vistas de caja, violín y ECDF
- Decir qué muestra una banda de error (desviación estándar, intervalo de percentiles o intervalo de confianza) y cuáles filas cuentan como réplicas independientes
- Comparar grupos en múltiplos pequeños con ejes compartidos y exportar la figura

## Requisitos previos

- Lo básico de Polars: filter, group_by, agg (nota puente al inicio de la lección)
- Lo básico de Matplotlib (figura, ejes, etiquetas)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Tablas en formato largo y distribuciones | 10 | básico | `#long-form-distributions` |
| Las estimaciones y lo que significan sus bandas | 12 | básico | `#estimates-and-intervals` |
| Múltiplos pequeños con ejes compartidos | 8 | básico | `#facets` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| El ciclo diario por región, con la dispersión entre estaciones | mínimo | `estimates-and-intervals` | `exercises/cycle.py` | `solutions/cycle.py` |

Verifique su trabajo con `uv run pytest units/07-seaborn --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/07-seaborn` las verifica.
