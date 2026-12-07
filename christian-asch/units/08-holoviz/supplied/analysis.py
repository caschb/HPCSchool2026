"""Funciones de análisis que comparten la lección, el explorador de Panel y la figura exportada.

Las vistas de esta unidad se construyen con estas funciones, así que el
explorador interactivo, la alternativa estática y la figura exportada muestran
los mismos números. Las unidades físicas viven en objetos
``holoviews.Dimension`` (``dimension``), no en etiquetas de ejes escritas a
mano: HoloViews las pone entonces en cada eje, barra de color y cuadro
emergente, con cualquier backend de graficado.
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

# Las vistas de aquí fijan opciones para ambos backends, lo cual necesita que ambos estén registrados.
# Importarlos (en lugar de llamar a hv.extension) también funciona fuera de un
# cuaderno: con `panel serve`, en scripts y en pruebas.
hv.Store.set_current_backend("bokeh")

# columna -> (etiqueta, unidad); las unidades son las que documenta el generador
VARIABLES: dict[str, tuple[str, str]] = {
    "temperature_c": ("Air temperature", "degC"),
    "relative_humidity_pct": ("Relative humidity", "%"),
    "precipitation_mm": ("Precipitation", "mm/h"),
    "pressure_hpa": ("Station pressure", "hPa"),
    "wind_speed_ms": ("Wind speed", "m/s"),
}

SOFTWARE = ("numpy", "polars", "holoviews", "hvplot", "bokeh", "datashader", "panel", "matplotlib")


def dataset(size: str = "small") -> Path:
    """Genera (una vez) y devuelve el directorio de las observaciones sintéticas de tamaño ``size``."""
    path = config.data_dir() / "observations" / size
    observations.write_dataset(path, size=size)
    return path


def manifest(size: str = "small") -> dict[str, Any]:
    return json.loads((dataset(size) / "manifest.json").read_text())


def load(size: str = "small", columns: Sequence[str] | None = None) -> pl.DataFrame:
    """Observaciones unidas con la región, el nombre y la elevación de cada estación.

    ``columns`` selecciona columnas de las observaciones (``station_id``, ``time``
    y ``quality`` siempre se leen); leer menos columnas de los tamaños mayores
    ahorra tiempo y memoria.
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
    """Una dimensión llamada ``name`` (por defecto: la columna) que lleva la etiqueta y la unidad de la variable."""
    label, unit = VARIABLES[variable]
    return hv.Dimension(name or variable, label=label, unit=unit)


def daily_summary(obs: pl.DataFrame, variable: str, region: str) -> pl.DataFrame:
    """Media, mínimo y máximo diarios de todas las lecturas buenas de una región.

    ``count`` es la cantidad de lecturas horarias detrás de cada valor: los días
    con caídas del sensor se apoyan en menos lecturas, y quien lee debe poder verlo.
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
    """Media diaria como una línea sobre la banda entre el mínimo y el máximo diarios."""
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
    """Dibuja un objeto de HoloViews con el backend matplotlib: una imagen estática alternativa.

    ``options`` son opciones de graficado del backend matplotlib para ``obj``
    (``aspect``, ``legend_position``, ...). La figura de matplotlib devuelta se
    muestra como PNG en un cuaderno, así que la figura sobrevive en copias
    estáticas (HTML exportado, un sitio web del curso) que no pueden ejecutar el
    JavaScript de la vista interactiva de Bokeh.
    """
    import matplotlib.dates as mdates

    obj = obj.opts(fig_size=fig_size, **options, backend="matplotlib")
    fig = hv.render(obj, backend="matplotlib")
    for ax in fig.axes:
        # Las marcas de fecha salen como marcas de tiempo completas que se traslapan; que HoloViews
        # o pandas haya instalado el formateador depende del tipo de elemento.
        dates = (mdates.DateFormatter, mdates.AutoDateFormatter)
        if isinstance(ax.xaxis.get_major_formatter(), dates) or isinstance(
            ax.xaxis.get_major_locator(), mdates.DateLocator
        ):
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    return fig


def provenance(size: str, **extra: Any) -> dict[str, Any]:
    """Lo que alguien necesita para regenerar una figura: identidad de los datos, software, selección."""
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
