"""Analysis functions shared by the lesson, the Panel explorer, and the exported figure.

Views in this unit are built from these functions, so the interactive
explorer, the static fallback, and the exported figure show the same numbers.
Physical units live in ``holoviews.Dimension`` objects (``dimension``), not in
hand-written axis labels: HoloViews then puts them on every axis, colour bar,
and hover tooltip, for every plotting backend.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

import holoviews as hv
import holoviews.plotting.bokeh
import holoviews.plotting.mpl
import polars as pl

from course_hpc import config, observations

# Views here set options for both backends, which needs both registered.
# Importing them (rather than calling hv.extension) also works outside a
# notebook: under `panel serve`, in scripts, and in tests.
hv.Store.set_current_backend("bokeh")

# column -> (label, unit); units as the generator documents them
VARIABLES: dict[str, tuple[str, str]] = {
    "temperature_c": ("Air temperature", "degC"),
    "relative_humidity_pct": ("Relative humidity", "%"),
    "precipitation_mm": ("Precipitation", "mm/h"),
    "pressure_hpa": ("Station pressure", "hPa"),
    "wind_speed_ms": ("Wind speed", "m/s"),
}

SOFTWARE = ("numpy", "polars", "holoviews", "hvplot", "bokeh", "datashader", "panel", "matplotlib")


def dataset(size: str = "small") -> Path:
    """Generate (once) and return the directory of the synthetic observations of ``size``."""
    path = config.data_dir() / "observations" / size
    observations.write_dataset(path, size=size)
    return path


def manifest(size: str = "small") -> dict[str, Any]:
    return json.loads((dataset(size) / "manifest.json").read_text())


def load(size: str = "small", columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Observations joined with each station's region, name, and elevation.

    ``columns`` selects observation columns (``station_id``, ``time``, and
    ``quality`` are always read); reading fewer columns of the larger sizes
    saves both time and memory.
    """
    path = dataset(size)
    wanted = None
    if columns is not None:
        wanted = list(dict.fromkeys(["station_id", "time", "quality", *columns]))
    obs = pl.read_parquet(path / "observations" / "*.parquet", columns=wanted)
    stations = pl.read_parquet(path / "stations.parquet").select(
        "station_id",
        pl.col("name").alias("station"),
        pl.col("region").cast(pl.String),
        "elevation_m",
    )
    return obs.join(stations, on="station_id", how="left")


def dimension(variable: str, name: str | None = None) -> hv.Dimension:
    """A dimension named ``name`` (default: the column) carrying the variable's label and unit."""
    label, unit = VARIABLES[variable]
    return hv.Dimension(name or variable, label=label, unit=unit)


def daily_summary(obs: pl.DataFrame, variable: str, region: str) -> pl.DataFrame:
    """Daily mean, minimum, and maximum over all good readings of one region.

    ``count`` is the number of hourly readings behind each value: days with
    sensor outages rest on fewer readings, and a reader should be able to see that.
    """
    return (
        obs.filter((pl.col("region") == region) & (pl.col("quality") == "good"))
        .group_by(pl.col("time").dt.truncate("1d").alias("day"))
        .agg(
            pl.col(variable).mean().cast(pl.Float64).alias("mean"),
            pl.col(variable).min().cast(pl.Float64).alias("low"),
            pl.col(variable).max().cast(pl.Float64).alias("high"),
            pl.col(variable).count().alias("count"),
        )
        .sort("day")
    )


def daily_view(obs: pl.DataFrame, variable: str, region: str) -> hv.Overlay:
    """Daily mean as a line over the band between the daily minimum and maximum."""
    table = daily_summary(obs, variable, region)
    value = dimension(variable, "mean")
    band = hv.Area(
        (table["day"], table["low"], table["high"]),
        kdims=["day"],
        vdims=[value, hv.Dimension("high", label=f"{value.label} (daily maximum)")],
        label="daily range (all stations)",
    )
    line = hv.Curve(
        table.select("day", "mean", "count").to_pandas(),
        kdims=["day"],
        vdims=[value, hv.Dimension("count", label="readings")],
        label="daily mean",
    )
    band.opts(alpha=0.35, color="#9ecae1", line_alpha=0, backend="bokeh")
    band.opts(alpha=0.35, color="#9ecae1", linewidth=0, backend="matplotlib")
    for backend in ("bokeh", "matplotlib"):
        line.opts(color="#08519c", backend=backend)
    return (band * line).relabel(f"{region}: {value.label}, synthetic observations")


def png_figure(obj: hv.core.Dimensioned, fig_size: float = 150, **options: Any) -> Any:
    """Render a HoloViews object with the matplotlib backend: a static fallback image.

    ``options`` are matplotlib-backend plot options for ``obj`` (``aspect``,
    ``legend_position``, ...). The returned matplotlib figure displays as a PNG
    in a notebook, so the figure survives in static copies (exported HTML, a
    course website) that cannot run the JavaScript of the interactive Bokeh view.
    """
    import matplotlib.dates as mdates

    obj = obj.opts(fig_size=fig_size, **options, backend="matplotlib")
    fig = hv.render(obj, backend="matplotlib")
    for ax in fig.axes:
        # Date ticks come out as full timestamps that overlap; whether HoloViews
        # or pandas installed the formatter depends on the element type.
        dates = (mdates.DateFormatter, mdates.AutoDateFormatter)
        if isinstance(ax.xaxis.get_major_formatter(), dates) or isinstance(
            ax.xaxis.get_major_locator(), mdates.DateLocator
        ):
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return fig


def provenance(size: str, **extra: Any) -> dict[str, Any]:
    """What a reader needs to regenerate a figure: data identity, software, selection."""
    m = manifest(size)
    versions = {}
    for package in SOFTWARE:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "data": {
            key: m[key]
            for key in ("dataset", "generator_version", "size", "seed", "rows", "content_sha256")
        },
        "data_note": m["note"],
        "generator": "course_hpc.observations.write_dataset",
        "software": versions,
        **extra,
    }
