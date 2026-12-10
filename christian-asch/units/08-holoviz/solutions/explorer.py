"""Referencia: explorar dos regiones con la misma variable y revisar sus tablas."""

from pathlib import Path

import panel as pn
import polars as pl

from course_hpc.units import load_module

analysis = load_module(Path(__file__).resolve().parents[1] / "supplied/analysis.py")


def comparison_view(obs: pl.DataFrame, region: str, other: str, variable: str):
    """Dos regiones con ejes compartidos para comparar la misma cantidad física."""
    return (
        analysis.daily_view(obs, variable, region)
        + analysis.daily_view(obs, variable, other)
    ).cols(1).opts(shared_axes=True)


def build(obs: pl.DataFrame):
    """Los tres controles actualizan las vistas y sus tablas de comprobación."""
    regions = sorted(obs["region"].unique().to_list())
    region = pn.widgets.Select(name="Región", options=regions, value="Highlands")
    other = pn.widgets.Select(name="Comparar con", options=regions, value="Caribbean")
    variable = pn.widgets.Select(
        name="Variable",
        options={label: column for column, (label, _) in analysis.VARIABLES.items()},
        value="temperature_c",
    )

    def tables(region, other, variable):
        return pn.Row(*[
            pn.Column(f"### {name}", analysis.daily_summary(obs, variable, name).head(7).to_pandas())
            for name in (region, other)
        ])

    # La banda es dispersión de observaciones, no incertidumbre de la media.
    return pn.Column(
        "## Comparar regiones · observaciones sintéticas",
        "Lecturas buenas. Línea: media diaria; banda: mínimo y máximo de todas las estaciones.",
        pn.Row(region, other, variable),
        pn.bind(lambda region, other, variable: comparison_view(obs, region, other, variable),
                region, other, variable),
        "Primeros siete días: contraste los valores con el hover.",
        pn.bind(tables, region, other, variable),
    )
