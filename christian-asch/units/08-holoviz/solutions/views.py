"""Solución: medias mensuales por región usando solo lecturas buenas, y una vista que lleva sus unidades."""

import holoviews as hv
import hvplot.polars  # noqa: F401  (registra el accesor .hvplot en los DataFrames de polars)
import polars as pl


def monthly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Media mensual de ``variable`` por región; la especificación está en el ejercicio."""
    return (
        obs.filter(pl.col("quality") == "good")
        .group_by("region", pl.col("time").dt.truncate("1mo").alias("month"))
        .agg(
            pl.col(variable).mean().cast(pl.Float64).alias("mean"),
            # count() omite los nulos, así que es la cantidad de lecturas en que se basa la media.
            pl.col(variable).count().alias("count"),
        )
        .drop_nulls("mean")
        .sort("region", "month")
    )


def monthly_view(table: pl.DataFrame, label: str, unit: str) -> hv.NdOverlay:
    """Una línea por región; la dimensión de valor lleva la etiqueta y la unidad de la variable."""
    view = table.hvplot.line(  # ty: ignore[unresolved-attribute]  (registrado por hvplot.polars)
        x="month", y="mean", by="region", hover_cols=["count"], width=700, height=350
    )
    return view.redim(mean=hv.Dimension("mean", label=label, unit=unit))
