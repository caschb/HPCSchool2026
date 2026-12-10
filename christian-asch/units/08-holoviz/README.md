# HoloViz: de una figura a un explorador

Después de preparar una figura para la comisión eléctrica, construya una herramienta que permita al lector elegir una comparación. La sesión pasa de hvPlot a controles de Panel y agregación de Datashader con observaciones meteorológicas sintéticas.

| | |
|---|---|
| Tiempo | 90 min, incluida una pausa de 5 min |
| Requisitos | pandas y Matplotlib básicos; lectura de filtros y agregaciones de Polars |
| Entorno | CPU; JupyterLab local con el entorno del curso o [Google Colab](../../colab/08-holoviz.ipynb) |
| Entrega | Un explorador con dos selectores y una comparación adicional, una vista exportada y un hallazgo respaldado por un número comprobado |

No necesita ejecutar otra unidad. El CSV de electricidad viene con el repositorio y las observaciones sintéticas se generan localmente con semilla fija. El núcleo usa 525 600 filas; los tamaños de millones de filas son opcionales. Una vez instalado el entorno, el cuaderno local no necesita conexión.

## Sesión

| Minutos | Trabajo |
|---|---|
| 0–10 | Preparación, prueba de comunicación con Python y consulta de la figura eléctrica |
| 10–25 | Observaciones horarias, medias diarias, unidades y significado de la banda |
| 25–45 | Construir y comprobar selectores de región y variable con `pn.bind` |
| 45–50 | Pausa |
| 50–70 | Overplotting, agregados de Datashader y verificación con NumPy |
| 70–85 | Extensión individual, hallazgo y prueba con otra persona |
| 85–90 | Exportar una vista y conservar la selección y procedencia |

## Preparación y comprobaciones

Abra `lesson.ipynb` desde esta carpeta con el kernel del curso. En Colab ejecute primero la preparación de la copia enlazada. La celda de interacción debe cambiar tanto la curva como el resultado numérico al mover el selector: compruébelo antes de iniciar el taller. Reinicie el kernel si acaba de instalar dependencias.

Los ejercicios principales se editan en celdas del cuaderno. Incluyen comprobaciones de argumentos, unidades y tablas. Las celdas iniciales funcionan, pero los selectores están incompletos deliberadamente; la comprobación del ejercicio A falla hasta corregirlo. No cargan respuestas de referencia. Para revisar el ejercicio B, cambie ambos controles y contraste el título, la unidad y un día con la tabla. La extensión y su claridad se revisan con otra persona.

El ejercicio adicional `exercises/views.py` mantiene las medias mensuales por región. Verifique con `uv run pytest units/08-holoviz --target exercises`; las soluciones se publican después de la sesión.

## Exportaciones y material opcional

El núcleo guarda `results/holoviz/vista.png`, `vista.html` y `vista.json` dentro de esta carpeta. En Colab una celda descarga los tres en un ZIP; guarde también una copia del cuaderno con sus cambios. La vista HTML conserva hover y zoom sobre los datos ya calculados.

El material opcional incluye el explorador de referencia en HTML con 30 estados precalculados, 5.3 millones de observaciones, campos de difusión con escala fija, metadatos incrustados y ejecución local con `panel serve`. La exportación de estados debe probarse con el kernel detenido y recorriendo todas las combinaciones. El HTML no ejecuta nuevas funciones Python ni recalcula Datashader al acercar.

`supplied/analysis.py` reúne carga, análisis, unidades y procedencia. `supplied/explorer.py` es una referencia completa y una aplicación local opcional. No sustituye el trabajo de conectar los controles en el cuaderno.

Antes de clase, pruebe en una sesión nueva de Colab y en JupyterLab: instalación, cambio de ambos controles, zoom con reagrupación, descarga y apertura del HTML sin kernel. La ejecución automática del código no comprueba la comunicación del navegador.

## Soluciones de la sesión revisada

El [cuaderno de soluciones](solutions/lesson.ipynb) desarrolla los ejercicios de selectores de región y variable de «HoloViz: de una figura a un explorador», verifica medias y conteos con pandas y agrega una comparación entre dos regiones. [solutions/explorer.py](solutions/explorer.py) contiene esa extensión reutilizable. El cuaderno funciona desde la carpeta de soluciones, la unidad o la raíz del curso, con el entorno del curso instalado. En Colab ejecute antes la preparación del curso.

Este cuaderno corresponde a la revisión de la lección en la rama `holoviz-retool`; el cuaderno principal de esta rama todavía conserva la versión anterior. La solución mensual existente en `solutions/views.py` sigue siendo la práctica adicional. Las exportaciones del cuaderno resuelto se guardan en `results/holoviz-solutions/` dentro de la unidad. Las interacciones deben comprobarse en el navegador; ejecutar el código no valida la comunicación de Colab o JupyterLab.
