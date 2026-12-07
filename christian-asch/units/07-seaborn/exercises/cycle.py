"""Ejercicio: el ciclo diario de temperatura por región, con la dispersión entre estaciones.

El código inicial corre y dibuja una figura plausible, pero no cumple ninguna
de las dos especificaciones de abajo: junta todas las lecturas de una región,
así que no quedan réplicas para una banda, y sus ejes llevan nombres de
columnas en lugar de unidades. Corrija ambas funciones.

Verifique con:  uv run pytest units/07-seaborn --target exercises
"""

import polars as pl
import seaborn as sns
from matplotlib.axes import Axes


def station_hourly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Media de ``variable`` para cada estación y hora del día.

    ``obs`` tiene (al menos) las columnas ``region``, ``station``, ``time``,
    ``quality`` y ``variable``.

    - use solo las lecturas cuya ``quality`` sea ``"good"``;
    - una fila por estación y hora del día (``pl.col("time").dt.hour()``, 0-23);
    - columnas ``region``, ``station``, ``hour``, ``mean`` (float64) y
      ``count``: la cantidad de lecturas no nulas en que se basa la media;
    - filas ordenadas por región, luego estación, luego hora.
    """
    return (
        obs.group_by("region", pl.col("time").dt.hour().alias("hour"))
        .agg(pl.col(variable).mean().alias("mean"))
        .sort("region", "hour")
    )


def daily_cycle_plot(table: pl.DataFrame, label: str, unit: str, ax: Axes | None = None) -> Axes:
    """Una línea por región a partir de la salida de ``station_hourly_means``.

    - ``sns.lineplot`` con ``hour`` en x, ``mean`` en y y un color por región;
    - cada línea es la media de las estaciones de la región, y su banda es una
      desviación estándar entre esas estaciones a cada lado (``errorbar="sd"``);
    - el eje y se etiqueta ``"<label> (<unit>)"`` y el eje x ``"hour of day"``.
    """
    return sns.lineplot(data=table.to_pandas(), x="hour", y="mean", hue="region", ax=ax)
