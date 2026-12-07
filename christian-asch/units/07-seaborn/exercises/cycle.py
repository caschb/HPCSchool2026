"""Exercise: the daily temperature cycle per region, with the spread between stations.

The starting code runs and draws a plausible figure, but it meets neither
specification below: it pools every reading of a region, so no replicates are
left for a band, and its axes carry column names instead of units. Fix both
functions.

Check with:  uv run pytest units/07-seaborn --target exercises
"""

import polars as pl
import seaborn as sns
from matplotlib.axes import Axes


def station_hourly_means(obs: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Mean of ``variable`` for each station and hour of the day.

    ``obs`` has (at least) the columns ``region``, ``station``, ``time``,
    ``quality``, and ``variable``.

    - use only readings whose ``quality`` is ``"good"``;
    - one row per station and hour of the day (``pl.col("time").dt.hour()``, 0-23);
    - columns ``region``, ``station``, ``hour``, ``mean`` (float64), and
      ``count``: the number of non-null readings the mean is based on;
    - rows sorted by region, then station, then hour.
    """
    return (
        obs.group_by("region", pl.col("time").dt.hour().alias("hour"))
        .agg(pl.col(variable).mean().alias("mean"))
        .sort("region", "hour")
    )


def daily_cycle_plot(table: pl.DataFrame, label: str, unit: str, ax: Axes | None = None) -> Axes:
    """One line per region from the output of ``station_hourly_means``.

    - ``sns.lineplot`` with ``hour`` on x, ``mean`` on y, and one colour per region;
    - each line is the mean over the region's stations, and its band is one
      standard deviation between those stations on either side (``errorbar="sd"``);
    - the y axis is labelled ``"<label> (<unit>)"`` and the x axis ``"hour of day"``.
    """
    return sns.lineplot(data=table.to_pandas(), x="hour", y="mean", hue="region", ax=ax)
