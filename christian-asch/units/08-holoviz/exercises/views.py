"""Ejercicio: preparar los datos para una vista mensual por región y darle a la vista sus unidades.

El código inicial corre y dibuja una figura plausible, pero los números y las
etiquetas no son lo que pide la especificación de abajo. Corrija ambas funciones.

Verifique con:  uv run pytest units/08-holoviz --target exercises
"""

import holoviews as hv
import hvplot.polars  # noqa: F401  (registra el accesor .hvplot en los DataFrames de polars)
import polars as pl


def monthly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Media mensual de ``variable`` por región.

    ``obs`` tiene (al menos) las columnas ``region``, ``time``, ``quality`` y ``variable``.

    - use solo las lecturas cuya ``quality`` sea ``"good"`` (las lecturas
      "suspect" son picos marcados; las lecturas "missing" no tienen valor);
    - una fila por región y mes calendario; ``month`` es el primer instante del
      mes (``pl.col("time").dt.truncate("1mo")``);
    - columnas ``region``, ``month``, ``mean`` (float64) y ``count``: la
      cantidad de lecturas no nulas en que se basa la media;
    - filas ordenadas por región y luego por mes.
    """
    return obs.group_by("region", pl.col("time").dt.truncate("1mo").alias("month")).agg(
        pl.col(variable).mean().alias("mean")
    )


def monthly_view(table: pl.DataFrame, label: str, unit: str) -> hv.NdOverlay:
    """Una línea por región a partir de la salida de ``monthly_means``.

    - un ``hv.NdOverlay`` con clave ``region`` (``by="region"`` en hvPlot);
    - x es ``month``; la dimensión de valor ``mean`` tiene la ``label`` y la
      ``unit`` dadas (``view.redim(mean=hv.Dimension("mean", label=..., unit=...))``),
      de modo que el eje, la leyenda y el cuadro emergente las muestren;
    - ``count`` está disponible en el cuadro emergente (``hover_cols``).
    """
    return table.hvplot.line(x="month", y="mean", by="region")
