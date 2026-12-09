# Retos para el hackatón de investigación (viernes)

Siete propuestas para quienes lleguen sin un proyecto propio. Cada una es una
hoja: la pregunta, los datos y cómo bajarlos, qué tener en la primera hora y
antes del almuerzo, metas para la tarde, qué significa terminar y las trampas
conocidas. Ninguna supone una plataforma: corren en cualquier máquina con
Python, y una GPU ayuda en los retos 5 y 6.

| Reto | Datos | Herramientas de la semana |
|---|---|---|
| [1. Un atlas de olas de calor marinas para Costa Rica](01-olas-de-calor-marinas/reto.pdf) | NOAA OISST, diario, 1982-2025 | Numba o JAX, HoloViews |
| [2. El valor b a lo largo de la Fosa Mesoamericana](02-valor-b-sismicidad/reto.pdf) | catálogo sísmico del USGS | JAX: grad y vmap |
| [3. Dengue y clima: ajustar un modelo epidémico con gradientes](03-dengue-y-clima/reto.pdf) | OpenDengue, Open-Meteo | JAX: diferenciación automática |
| [4. Dónde faltan registros de biodiversidad en Costa Rica](04-vacios-de-biodiversidad/reto.pdf) | GBIF | Datashader, HoloViews |
| [5. ¿Cuándo se paga solo un modelo sustituto?](05-sustituto-neuronal/reto.pdf) | generados con el solucionador del curso | JAX, PyTorch, medición de tiempos |
| [6. Exactitud contra energía](06-exactitud-y-energia/reto.pdf) | CIFAR-10 | Optuna, PyTorch |
| [7. Cambio de cobertura en la zona norte con Sentinel-2](07-cambio-de-cobertura-sentinel2/reto.pdf) | Sentinel-2 en Planetary Computer | Dask, Datashader (riesgo alto) |

Los comandos de descarga de las hojas se probaron el 8 de diciembre de 2026.
La descarga del reto 1 tarda cerca de hora y media (el servidor entrega unos
dos minutos por año); si se quiere ahorrar ese tiempo a los equipos, conviene
bajar el recorte una vez y repartirlo.

Para compilar una hoja, desde su directorio: `latexmk -lualatex reto.tex`.
El preámbulo compartido es `preambulo.tex`.
