from datetime import datetime

import holoviews as hv
import numpy as np
import pandas as pd
import polars as pl
import pytest

from course_hpc import observations


@pytest.fixture(scope="module")
def obs() -> pl.DataFrame:
    # 70 days cross two month boundaries; generated in memory in well under a second.
    st = observations.stations(12)
    frames = []
    for station_id, elevation, region in zip(
        st["station_id"], st["elevation_m"], st["region"], strict=True
    ):
        columns = observations.station_observations(
            int(station_id), float(elevation), str(region), days=70
        )
        # The Parquet files store missing readings as nulls, not NaN.
        frame = pl.DataFrame(columns).fill_nan(None)
        frames.append(frame.with_columns(region=pl.lit(str(region))))
    return pl.concat(frames)


def reference_means(obs: pl.DataFrame, variable: str) -> pd.DataFrame:
    """The same aggregation computed with pandas, independently of polars."""
    df = obs.to_pandas()
    df = df[df["quality"] == "good"]
    grouped = df.groupby(["region", df["time"].dt.to_period("M")])[variable]
    out = grouped.agg(["mean", "count"]).reset_index()
    out["month"] = out["time"].dt.to_timestamp()
    return out.sort_values(["region", "month"]).reset_index(drop=True)


def test_monthly_means_use_good_readings_only(unit_module, obs):
    table = unit_module("views.py").monthly_means(obs, "temperature_c")
    expected = reference_means(obs, "temperature_c")
    assert table.columns[:4] == ["region", "month", "mean", "count"]
    assert table.height == len(expected) == 6 * 3
    assert table["region"].to_list() == expected["region"].tolist(), "sort by region, then month"
    assert table["month"].to_list() == expected["month"].tolist()
    # A polars mean and a pandas mean of the same float32 values agree to
    # rounding; including the flagged spikes moves monthly means by about 0.01-0.1 degC.
    np.testing.assert_allclose(table["mean"].to_numpy(), expected["mean"].to_numpy(), atol=1e-5)
    np.testing.assert_array_equal(table["count"].to_numpy(), expected["count"].to_numpy())


def test_count_is_the_number_of_readings_behind_the_mean(unit_module):
    obs = pl.DataFrame(
        {
            "region": ["A", "A", "A", "A", "A", "B"],
            "time": [
                datetime(2024, 1, 31, 23),
                datetime(2024, 1, 31, 22),
                datetime(2024, 2, 1, 0),  # first hour of February
                datetime(2024, 1, 15, 12),
                datetime(2024, 1, 15, 13),
                datetime(2024, 3, 1, 0),
            ],
            "quality": ["good", "good", "good", "suspect", "good", "suspect"],
            "temperature_c": [20.0, 22.0, 30.0, 99.0, None, 50.0],
        }
    )
    table = unit_module("views.py").monthly_means(obs, "temperature_c")
    # Region B has no good reading, so it has no row (not a row with a missing mean).
    assert table.select("region", "month", "mean", "count").rows() == [
        ("A", datetime(2024, 1, 1), 21.0, 2),
        ("A", datetime(2024, 2, 1), 30.0, 1),
    ]


def test_view_has_one_curve_per_region_with_units(unit_module, obs):
    views = unit_module("views.py")
    table = views.monthly_means(obs, "relative_humidity_pct")
    view = views.monthly_view(table, "Relative humidity", "%")
    assert isinstance(view, hv.NdOverlay)
    assert [d.name for d in view.kdims] == ["region"]
    assert sorted(view.keys()) == sorted(table["region"].unique().to_list())
    curve = view[table["region"][0]]
    assert isinstance(curve, hv.Curve)
    assert curve.kdims[0].name == "month"
    value = curve.vdims[0]
    assert (value.name, value.label, value.unit) == ("mean", "Relative humidity", "%")
    assert value.pprint_label == "Relative humidity (%)"
    assert "count" in [d.name for d in curve.vdims], "show the count in the hover (hover_cols)"
    first = table.filter(pl.col("region") == table["region"][0])
    np.testing.assert_allclose(curve.dimension_values("mean"), first["mean"].to_numpy())
