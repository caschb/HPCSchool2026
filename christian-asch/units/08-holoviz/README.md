# Visualización científica con HoloViz

Construir figuras de las que se puedan tomar números: unidades y escalas de color, vistas de hvPlot/HoloViews de observaciones y de un campo numérico, agregados de Datashader verificados sobre millones de puntos, un explorador de Panel y figuras exportadas que llevan su procedencia.

| | |
|---|---|
| Tiempo | 90 min |
| Hardware | Cualquier máquina con 2 GB de memoria libre; en Kabré, una sesión de Jupyter (Open OnDemand) con 1-2 núcleos. Servir Panel desde un nodo de cómputo necesita un túnel SSH o un proxy |
| Producto final | Una figura exportada de temperatura mensual (PNG, SVG, HTML interactivo) con un registro de procedencia incrustado, y un explorador en HTML independiente |

## Resultados de aprendizaje

- Elegir escalas y límites de color que mantengan comparables los campos que se comparan, y escalas divergentes solo para datos con signo
- Asociar unidades físicas a las dimensiones de HoloViews para que cada eje, barra de color y cuadro emergente las muestre
- Preparar datos agregados para una vista y verificarlos contra un cálculo independiente
- Agregar millones de puntos con Datashader y verificar el agregado contra np.histogram2d
- Explorar datos con una aplicación de Panel enlazada a funciones de análisis, con una alternativa estática
- Exportar una figura con la identidad de los datos, la selección, las unidades y el software necesarios para reproducirla

## Requisitos previos

- Lo básico de Polars: filter, group_by, agg (nota puente al inicio de la lección)
- Lo básico de Matplotlib (imshow, plot, barras de color)

No hace falta ningún archivo producido por otra unidad: el código inicial, los datos y los resultados de referencia están en esta carpeta.

## Secciones

| Sección | Min | Nivel | Ancla en `lesson.ipynb` |
|---|---:|---|---|
| Principios para graficar | 10 | básico | `#plotting-principles` |
| Vistas de hvPlot y HoloViews | 20 | básico | `#hvplot-views` |
| Datashader: agregar y luego dibujar | 30 | básico | `#datashader` |
| Exploración interactiva con Panel | 20 | básico | `#panel-exploration` |
| Exportar una figura que alguien pueda reproducir | 10 | básico | `#export-and-static` |

## Ejercicios

| Ejercicio | Nivel | Sección | Archivo inicial | Respuesta de referencia |
|---|---|---|---|---|
| Medias mensuales por región, con unidades | mínimo | `hvplot-views` | `exercises/views.py` | `solutions/views.py` |

Verifique su trabajo con `uv run pytest units/08-holoviz --target exercises`. Las respuestas de referencia (`solutions/`) se agregan después de la sesión; entonces `uv run pytest units/08-holoviz` las verifica.

## Datos y resultados de referencia

- `supplied/analysis.py` (referencia): funciones de análisis que comparten la lección, el explorador de Panel y la figura exportada (carga, resúmenes diarios, unidades, dibujo estático, procedencia)
- `supplied/explorer.py` (referencia): explorador de Panel con controles de región y variable enlazados a analysis.daily_view; también corre con `panel serve`
