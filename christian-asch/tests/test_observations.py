import json
from pathlib import Path

import numpy as np
import pytest

# The observations dataset belongs to the data units; their environment has these.
pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")

from course_hpc import observations  # noqa: E402

FIXTURE = Path(__file__).parents[1] / "datasets" / "fixtures" / "observations-tiny"


def test_generator_reproduces_committed_fixture():
    # Stored reference results in the data lessons are computed from these
    # values; a generator change must be deliberate (bump GENERATOR_VERSION and
    # regenerate fixtures and references).
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    assert manifest["generator_version"] == observations.GENERATOR_VERSION
    assert observations.content_hash("tiny", manifest["seed"]) == manifest["content_sha256"]


def test_station_series_is_independent_of_generation_order():
    a = observations.station_observations(7, 1200.0, "Central Valley", days=3)
    observations.station_observations(3, 50.0, "Caribbean", days=3)
    b = observations.station_observations(7, 1200.0, "Central Valley", days=3)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def test_written_dataset_has_expected_schema_and_physical_ranges():
    df = pl.read_parquet(FIXTURE / "observations" / "*.parquet")
    count, days = observations.SIZES["tiny"]
    assert df.height == count * days * 24
    assert df.columns == list(observations.OBSERVATION_COLUMNS)
    good = df.filter(pl.col("quality") == "good")
    assert good["temperature_c"].is_between(-5, 40).all()
    assert good["relative_humidity_pct"].is_between(15, 100).all()
    # Missing readings are nulls in Parquet, and only where quality says so.
    missing = df.filter(pl.col("temperature_c").is_null())
    assert missing.height > 0 and (missing["quality"] == "missing").all()
