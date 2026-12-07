"""A small Panel explorer: two widgets bound to the unit's analysis functions.

In a notebook:      explorer.build(analysis.load("small"))
As a web app:       uv run panel serve units/08-holoviz/supplied/explorer.py --port 5006

The widgets only choose arguments; every number shown comes from
``analysis.daily_view``, which the lesson also calls directly. That is what
keeps the interactive view, its static fallback, and an exported figure
consistent.
"""

from __future__ import annotations

from pathlib import Path

import panel as pn
import polars as pl

from course_hpc.units import load_module

analysis = load_module(Path(__file__).resolve().parent / "analysis.py")


def build(obs: pl.DataFrame) -> pn.viewable.Viewable:
    regions = sorted(obs["region"].unique().to_list())
    variables = {label: column for column, (label, _) in analysis.VARIABLES.items()}
    region = pn.widgets.Select(name="Region", options=regions, value=regions[0])
    variable = pn.widgets.Select(name="Variable", options=variables, value="temperature_c")

    def view(region: str, variable: str):
        return analysis.daily_view(obs, variable, region).opts(
            width=650, height=320, legend_position="top_left", show_grid=True
        )

    return pn.Row(
        pn.Column(
            "### Observations explorer",
            region,
            variable,
            pn.pane.Markdown(
                "Synthetic hourly data, good-quality readings only. Line: daily mean;"
                " band: daily minimum to maximum over all stations of the region."
            ),
            width=250,
            height=320,
        ),
        # Explicit size: Bokeh warns about a fixed-size layout without one.
        pn.pane.HoloViews(pn.bind(view, region, variable), width=650, height=320),
    )


if pn.state.served:
    pn.extension()
    build(analysis.load("small")).servable(title="Observations explorer")
