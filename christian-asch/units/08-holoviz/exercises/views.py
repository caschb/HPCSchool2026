"""Exercise: prepare the data for a monthly view per region, and give the view its units.

The starting code runs and draws a plausible figure, but the numbers and the
labels are not what the specification below asks for. Fix both functions.

Check with:  uv run pytest units/08-holoviz --target exercises
"""

import holoviews as hv
import hvplot.polars  # noqa: F401  (registers the .hvplot accessor on polars DataFrames)
import polars as pl


def monthly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Monthly mean of ``variable`` per region.

    ``obs`` has (at least) the columns ``region``, ``time``, ``quality``, and ``variable``.

    - use only readings whose ``quality`` is ``"good"`` ("suspect" readings
      are flagged spikes; "missing" readings have no value);
    - one row per region and calendar month; ``month`` is the first instant of
      the month (``pl.col("time").dt.truncate("1mo")``);
    - columns ``region``, ``month``, ``mean`` (float64), and ``count``: the
      number of non-null readings the mean is based on;
    - rows sorted by region, then month.
    """
    return obs.group_by("region", pl.col("time").dt.truncate("1mo").alias("month")).agg(
        pl.col(variable).mean().alias("mean")
    )


def monthly_view(table: pl.DataFrame, label: str, unit: str) -> hv.NdOverlay:
    """One line per region from the output of ``monthly_means``.

    - an ``hv.NdOverlay`` keyed by ``region`` (``by="region"`` in hvPlot);
    - x is ``month``; the value dimension ``mean`` has the given ``label`` and
      ``unit`` (``view.redim(mean=hv.Dimension("mean", label=..., unit=...))``),
      so that axis, legend, and hover show them;
    - ``count`` is available in the hover tooltip (``hover_cols``).
    """
    return table.hvplot.line(x="month", y="mean", by="region")
