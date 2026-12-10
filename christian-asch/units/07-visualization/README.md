# Visualización. Contar una historia con datos

Una comisión revisa el plan de expansión eléctrica de Costa Rica. La generación renovable anual fue casi igual en 2019 y 2024, pero la brecha con la demanda pasó de 117 a 1 555 GWh. En el cuaderno, usted explica la diferencia, prueba dos formas de mostrar los mismos datos y prepara su propia comparación para la comisión.

| | |
|---|---|
| Tiempo | 11:00 a 13:00, con una pausa de 5 min |
| Requisitos | Lo básico de Matplotlib (`plot`, `bar`) y pandas |
| Entorno | Kernel del curso en Kabré o en su equipo. En Google Colab, use la [copia de la unidad](../../colab/07-visualization.ipynb) y ejecute su celda de preparación. Cualquier CPU sirve |
| Entrega | Una Gran Idea y una figura sobre la generación térmica de 2024, revisadas con otra persona |

Los CSV vienen con el repositorio. Una vez preparado el entorno local, el cuaderno funciona sin conexión y sin archivos producidos por otras unidades.

## Catálogo para consulta

El [cuaderno ejecutable](catalogo.ipynb) y el [PDF de nueve páginas](catalogo.pdf) reúnen las mismas 22 visualizaciones y una guía rápida de Matplotlib y Seaborn. En el cuaderno puede leer las figuras guardadas o ejecutar la preparación y modificar un ejemplo. Cada entrada acompaña la figura con una lectura de los datos y explica cómo interpretar su escala.

Además de los gráficos de la sesión, el catálogo incluye composición porcentual, áreas apiladas, cajas, distribuciones acumuladas, intervalos, densidad en hexágonos, curvas de nivel y campos de flechas. El violín, el gráfico de crestas y la nube de lluvia (raincloud plot) muestran las mismas ejecuciones y permiten comparar tres formas de leer su distribución. La nube de lluvia combina una densidad suavizada, una caja y todas las observaciones individuales. El catálogo también incluye el volcán de cambios de rendimiento, el Sankey del balance eléctrico y el diagrama aluvial de una cohorte de tareas. Los tiempos de ejecución son simulados y están identificados como tales. El entorno del curso instala Seaborn y SciPy con el extra `sessions`. Para regenerar ambos formatos con los CSV locales, ejecute `python catalogo.py` desde esta carpeta.

## Sesión

| Hora | Min | Trabajo en clase | Sección |
|---|---:|---|---|
| 11:00–11:15 | 15 | Abra el cuaderno, lea las dos líneas y contraste su primera explicación con las cifras del ICE | `#context` |
| 11:15–11:30 | 15 | Reconstruya el balance de 2024 con la cascada y escriba su Gran Idea | `#visual` |
| 11:30–11:50 | 20 | En parejas, dibujen dos bocetos, rotulen el mayor excedente y elijan una figura para cada consulta | `#taller` |
| 11:50–12:05 | 15 | Pruebe los cambios de la figura de líneas y contraste su primera lectura con la de otra persona | `#clutter` |
| 12:05–12:10 | 5 | Pausa | |
| 12:10–12:25 | 15 | Ensaye la presentación con tres títulos y responda la pregunta sobre 2025 | `#story` |
| 12:25–12:55 | 30 | Prepare, pruebe y revise su figura sobre generación térmica | `#exercise` |
| 12:55–13:00 | 5 | Dos parejas muestran cómo cambia la lectura al elegir otro año | Cierre |

Para conducir el taller, dé cuatro minutos para el boceto antes de proyectar las barras. Al recoger las respuestas, pida a alguien que muestre dónde leyó el excedente de 2021 (1 015 GWh) y a otra persona que identifique los valores de demanda cuya diferencia da 1 456 GWh. Si una pareja termina antes, pídale que pruebe su rótulo con una tercera persona que solo vea la figura.

Reserve los primeros diez minutos del encargo individual para elegir el año y escribir el título, diez para dibujar y comprobar la figura, y los últimos diez para recoger una lectura, corregir y volver a mostrarla. Si la preparación de Colab consume parte del inicio, muestre la secuencia de limpieza una sola vez y mantenga la prueba entre pares.

El material opcional incluye otros gráficos, una comparación entre fuentes de datos y la exportación a PNG para una diapositiva y PDF para una columna de artículo.

## Encargo

Complete `thermal_figure` en el cuaderno. Elija el año de comparación, redacte el título de acción y revise la figura después de escuchar la primera lectura de otra persona. La celda siguiente llama a `course_hpc.viz_checks.check_figure` para comprobar las barras, la unidad, la presencia de título y la fuente. El [cuaderno de soluciones](solutions/lesson.ipynb) desarrolla las respuestas del taller y usa la [figura de referencia](solutions/figure.py) para comparar 2024 con 2025. Ejecute `uv run pytest units/07-visualization` para verificarla.

## Datos

- `data/costa-rica-electricity.csv` contiene producción de electricidad por fuente, intercambio neto y demanda en GWh por año, de 2015 a 2025. Se transcribió de la Tabla 5 del *Informe Anual 2025* de la División Operación y Control del Sistema Eléctrico (DOCSE) del ICE. [Portal del operador](https://apps.grupoice.com/CenceWeb/)
- `data/world-electricity.csv` contiene indicadores de electricidad, población y PIB por país y año, de 2015 a 2025. Es un extracto de la compilación de Our World in Data, con datos de electricidad de Ember. La compilación usa la licencia CC BY 4.0. El material opcional emplea una muestra de 2022 para la dispersión y compara los registros para Costa Rica con los del operador. [Compilación de energía de Our World in Data](https://github.com/owid/energy-data)

El caso toma como modelo el capítulo 8 de *Storytelling with Data*, de Cole Nussbaumer Knaflic (Wiley, 2015). Las figuras y el código de la unidad se elaboraron para estos datos.
