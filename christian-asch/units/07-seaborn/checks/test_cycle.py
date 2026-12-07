from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pytest

from course_hpc import observations


@pytest.fixture(scope="module")
def obs() -> pl.DataFrame:
    # 12 stations, two per region, three weeks: generated in memory in well under a second.
    st = observations.stations(12)
    frames = []
    for station_id, name, elevation, region in zip(
        st["station_id"], st["name"], st["elevation_m"], st["region"], strict=True
    ):
        columns = observations.station_observations(
            int(station_id), float(elevation), str(region), days=21
        )
        # The Parquet files store missing readings as nulls, not NaN.
        frame = pl.DataFrame(columns).fill_nan(None)
        frames.append(frame.with_columns(region=pl.lit(str(region)), station=pl.lit(str(name))))
    return pl.concat(frames)


def reference_means(obs: pl.DataFrame, variable: str) -> pd.DataFrame:
    """The same aggregation computed with pandas, independently of polars."""
    df = obs.to_pandas()
    df = df[df["quality"] == "good"]
    grouped = df.groupby(["region", "station", df["time"].dt.hour.rename("hour")])[variable]
    return grouped.agg(["mean", "count"]).reset_index().sort_values(["region", "station", "hour"])


def test_one_row_per_station_and_hour_from_good_readings(unit_module, obs):
    table = unit_module("cycle.py").station_hourly_means(obs, "temperature_c")
    expected = reference_means(obs, "temperature_c")
    assert table.columns[:5] == ["region", "station", "hour", "mean", "count"]
    assert table.height == len(expected) == 12 * 24, "one row per station and hour of the day"
    assert table["station"].to_list() == expected["station"].tolist(), (
        "sort by region, station, hour"
    )
    assert table["hour"].to_list() == expected["hour"].tolist()
    # Flagged spikes move hourly means by about 0.01-0.1 degC; float32 rounding is far smaller.
    np.testing.assert_allclose(table["mean"].to_numpy(), expected["mean"].to_numpy(), atol=1e-5)
    np.testing.assert_array_equal(table["count"].to_numpy(), expected["count"].to_numpy())


def test_count_is_the_number_of_good_non_null_readings(unit_module):
    obs = pl.DataFrame(
        {
            "region": ["A"] * 5,
            "station": ["s1", "s1", "s1", "s1", "s2"],
            "time": [
                datetime(2024, 1, 1, 6),
                datetime(2024, 1, 2, 6),
                datetime(2024, 1, 3, 6),
                datetime(2024, 1, 4, 6),
                datetime(2024, 1, 1, 6),
            ],
            "quality": ["good", "good", "suspect", "good", "suspect"],
            "temperature_c": [20.0, 22.0, 99.0, None, 50.0],
        }
    )
    table = unit_module("cycle.py").station_hourly_means(obs, "temperature_c")
    # Station s2 has no good reading, so it has no row (not a row with a missing mean).
    assert table.select("region", "station", "hour", "mean", "count").rows() == [
        ("A", "s1", 6, 21.0, 2)
    ]


def test_plot_shows_regional_mean_and_spread_between_stations_with_units(unit_module, obs):
    cycle = unit_module("cycle.py")
    table = cycle.station_hourly_means(obs, "temperature_c")
    fig, ax = plt.subplots()
    try:
        returned = cycle.daily_cycle_plot(table, "Air temperature", "degC", ax=ax)
        assert returned is ax
        assert ax.get_ylabel() == "Air temperature (degC)"
        assert ax.get_xlabel() == "hour of day"
        regions = [text.get_text() for text in ax.get_legend().get_texts()]
        assert regions == sorted(table["region"].unique().to_list())
        lines = [line for line in ax.lines if len(line.get_xdata()) == 24]
        assert len(lines) == len(regions) == 6, "one line per region"
        between = (
            reference_means(obs, "temperature_c")
            .groupby(["region", "hour"])["mean"]
            .agg(["mean", "std"])
        )
        assert len(ax.collections) == 6, 'one band per region (errorbar="sd")'
        for region, line, band in zip(regions, lines, ax.collections, strict=True):
            expected = between.loc[region]
            np.testing.assert_allclose(line.get_ydata(), expected["mean"].to_numpy(), atol=1e-5)
            vertices = np.asarray(band.get_paths()[0].vertices)[:, 1]
            np.testing.assert_allclose(
                [vertices.min(), vertices.max()],
                [
                    (expected["mean"] - expected["std"]).min(),
                    (expected["mean"] + expected["std"]).max(),
                ],
                atol=1e-5,
                err_msg="the band is one standard deviation between stations on either side",
            )
    finally:
        plt.close(fig)
