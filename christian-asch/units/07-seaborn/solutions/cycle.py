"""Solución de referencia: el ciclo diario por región, con la dispersión entre estaciones."""

import polars as pl
import seaborn as sns
from matplotlib.axes import Axes


def station_hourly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    return (
        obs.filter(pl.col("quality") == "good")
        .group_by("region", "station", pl.col("time").dt.hour().alias("hour"))
        .agg(
            pl.col(variable).mean().cast(pl.Float64).alias("mean"),
            pl.col(variable).count().alias("count"),
        )
        .sort("region", "station", "hour")
    )


def daily_cycle_plot(table: pl.DataFrame, label: str, unit: str, ax: Axes | None = None) -> Axes:
    # Seaborn toma la media sobre las filas que comparten un x y un color: aquí
    # las estaciones de una región, así que "sd" es la dispersión entre estaciones.
    ax = sns.lineplot(
        data=table.to_pandas(), x="hour", y="mean", hue="region", errorbar="sd", ax=ax
    )
    ax.set(xlabel="hour of day", ylabel=f"{label} ({unit})")
    return ax
