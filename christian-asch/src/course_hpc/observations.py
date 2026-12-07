"""Deterministic synthetic environmental observations: the course's shared tabular example.

The data imitate hourly weather-station records over a mountainous tropical
region (coordinates inside Costa Rica's bounding box) but are **synthetic**:
station names, values, and gaps are generated, not measured. They contain the
features the data lessons need: physically related variables, a seasonal and
daily cycle, elevation dependence, missing values, and flagged outliers.

Each station's hourly series draws from its own random stream seeded by
``(seed, station_id)``, so it does not depend on the order in which stations
are generated or how they are split into files; chunks can be written in
parallel. Station metadata (region, elevation) depends on the dataset size. Values are rounded to
instrument resolution (0.1 or 0.01 units); the content hash in the manifest is
computed from those rounded values.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

GENERATOR_VERSION = 1
DEFAULT_SEED = 20261005
START = np.datetime64("2024-01-01T00:00", "h")
STATIONS_PER_PART = 50

# (stations, days); hourly rows = stations * days * 24
SIZES: dict[str, tuple[int, int]] = {
    "tiny": (12, 14),  # 4_032 rows: committed fixture, unit tests
    "small": (60, 365),  # 525_600 rows: laptop exercises
    "medium": (200, 3 * 365),  # 5_256_000 rows: timing differences become visible
    "large": (1000, 5 * 365),  # 43_800_000 rows: Datashader, GPU dataframes; cluster only
}

REGIONS = (
    "Pacific North",
    "Northern Plains",
    "Central Valley",
    "Highlands",
    "Caribbean",
    "Pacific South",
)
# Rough (lat, lon) centres and typical elevations (m) per synthetic region.
REGION_SHAPE = {
    "Pacific North": ((10.4, -85.4), 150.0),
    "Northern Plains": ((10.6, -84.4), 120.0),
    "Central Valley": ((9.95, -84.1), 1150.0),
    "Highlands": ((9.5, -83.7), 2300.0),
    "Caribbean": ((10.0, -83.2), 60.0),
    "Pacific South": ((8.8, -83.2), 200.0),
}

OBSERVATION_COLUMNS = (
    "station_id",
    "time",
    "temperature_c",
    "relative_humidity_pct",
    "precipitation_mm",
    "pressure_hpa",
    "wind_speed_ms",
    "quality",
)
QUALITY_LEVELS = ("good", "suspect", "missing")


def stations(count: int, seed: int = DEFAULT_SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, 0])
    station_id = np.arange(1, count + 1, dtype=np.int32)
    region_index = np.arange(count) % len(REGIONS)
    rng.shuffle(region_index)
    lat = np.empty(count)
    lon = np.empty(count)
    elevation = np.empty(count)
    for k, region in enumerate(REGIONS):
        mask = region_index == k
        (clat, clon), elev = REGION_SHAPE[region]
        m = int(mask.sum())
        lat[mask] = clat + rng.normal(0, 0.25, m)
        lon[mask] = clon + rng.normal(0, 0.25, m)
        elevation[mask] = np.clip(elev + rng.normal(0, 0.35 * elev + 50, m), 2, 3400)
    names = np.array(
        [
            f"{REGIONS[r].split()[0][:3].upper()}-{i:04d}"
            for r, i in zip(region_index, station_id, strict=True)
        ]
    )
    return {
        "station_id": station_id,
        "name": names,
        "region": np.array(REGIONS)[region_index],
        "latitude": np.round(np.clip(lat, 8.0, 11.2), 4),
        "longitude": np.round(np.clip(lon, -85.9, -82.6), 4),
        "elevation_m": np.round(elevation, 0).astype(np.float32),
    }


def _ar1(shocks: np.ndarray, phi: float, block: int = 256) -> np.ndarray:
    """``a[t] = phi * a[t-1] + shocks[t]`` without a Python loop per element.

    Within a block, ``a[t0 + j] = phi**j * (phi * a[t0 - 1] + sum_k shocks[t0 + k] * phi**-k)``.
    Blocks keep ``phi**-k`` far from overflow for long series.
    """
    out = np.empty_like(shocks)
    previous = 0.0
    powers = phi ** np.arange(block)
    for t0 in range(0, len(shocks), block):
        s = shocks[t0 : t0 + block]
        p = powers[: len(s)]
        out[t0 : t0 + len(s)] = p * (phi * previous + np.cumsum(s / p))
        previous = out[t0 + len(s) - 1]
    return out


def station_observations(
    station_id: int, elevation_m: float, region: str, days: int, seed: int = DEFAULT_SEED
) -> dict[str, np.ndarray]:
    """Hourly records for one station; independent of every other station."""
    rng = np.random.default_rng([seed, int(station_id)])
    hours = days * 24
    time = START + np.arange(hours).astype("timedelta64[h]")
    hour_of_day = np.arange(hours) % 24
    day_of_year = (np.arange(hours) // 24) % 365

    caribbean = region == "Caribbean"
    # Dry season Dec-Apr on the Pacific side; the Caribbean side rains year round.
    wet = 0.5 + 0.5 * np.sin(2 * np.pi * (day_of_year - 100) / 365)
    if caribbean:
        wet = 0.7 + 0.3 * wet

    # AR(1) weather anomaly with a timescale of about two days.
    phi = np.exp(-1 / 48)
    shocks = rng.normal(0, 0.6, hours)
    shocks[0] /= np.sqrt(1 - phi**2)  # start from the stationary distribution
    anomaly = _ar1(shocks, phi)

    base = 27.5 - 6.5e-3 * elevation_m  # lapse rate 6.5 K/km
    diurnal = 4.0 * np.sin(2 * np.pi * (hour_of_day - 9) / 24)
    seasonal = 1.2 * np.sin(2 * np.pi * (day_of_year - 60) / 365)
    temperature = base + diurnal * (1 - 0.4 * wet) + seasonal + anomaly

    rain_probability = 0.02 + 0.12 * wet * (1 + 0.8 * (hour_of_day >= 13) * (hour_of_day <= 18))
    raining = rng.random(hours) < rain_probability
    precipitation = np.where(raining, rng.gamma(0.7, 3.5, hours), 0.0)

    humidity = 78 + 15 * wet - 2.5 * diurnal - 1.5 * anomaly + 8 * raining + rng.normal(0, 3, hours)
    humidity = np.clip(humidity, 15, 100)

    pressure = 1013.25 * (1 - 2.25577e-5 * elevation_m) ** 5.25588
    pressure = pressure + 1.5 * np.sin(2 * np.pi * (hour_of_day - 10) / 12) - 0.4 * anomaly
    pressure += rng.normal(0, 0.3, hours)

    wind = np.abs(
        2.5 + 1.5 * np.sin(2 * np.pi * (hour_of_day - 14) / 24) + rng.normal(0, 1.2, hours)
    )

    quality = np.zeros(hours, dtype=np.int8)
    # Sensor outages: a few contiguous gaps per year.
    for _ in range(rng.poisson(3 * days / 365 + 0.5)):
        start = rng.integers(0, hours)
        quality[start : start + rng.integers(2, 36)] = 2
    # Isolated spikes that a quality check should catch.
    spikes = (rng.random(hours) < 0.003) & (quality == 0)
    temperature = np.where(
        spikes, temperature + rng.choice([-1, 1], hours) * rng.uniform(12, 25, hours), temperature
    )
    quality[spikes] = 1

    missing = quality == 2
    nan = np.float32(np.nan)
    return {
        "station_id": np.full(hours, station_id, dtype=np.int32),
        "time": time.astype("datetime64[us]"),
        "temperature_c": np.where(missing, nan, np.round(temperature, 1)).astype(np.float32),
        "relative_humidity_pct": np.where(missing, nan, np.round(humidity, 1)).astype(np.float32),
        "precipitation_mm": np.where(missing, nan, np.round(precipitation, 1)).astype(np.float32),
        "pressure_hpa": np.where(missing, nan, np.round(pressure, 1)).astype(np.float32),
        "wind_speed_ms": np.where(missing, nan, np.round(wind, 1)).astype(np.float32),
        "quality": np.array(QUALITY_LEVELS)[quality],
    }


def _hash_columns(columns: dict[str, np.ndarray], digest: Any) -> None:
    for name in sorted(columns):
        values = columns[name]
        digest.update(name.encode())
        if values.dtype.kind in "US":
            digest.update("\x00".join(values.tolist()).encode())
        else:
            digest.update(np.ascontiguousarray(values).tobytes())


def _table(columns: dict[str, np.ndarray]) -> Any:
    import pyarrow as pa

    arrays = {}
    for name, values in columns.items():
        if values.dtype.kind == "f":
            # NaN marks a missing reading; Arrow and Parquet represent it as null.
            arrays[name] = pa.array(values, mask=np.isnan(values))
        elif name in ("quality", "region"):
            arrays[name] = pa.array(values.tolist()).dictionary_encode()
        else:
            arrays[name] = pa.array(values)
    return pa.table(arrays)


def write_dataset(out: str | Path, size: str = "small", seed: int = DEFAULT_SEED) -> list[Path]:
    """Write ``stations.parquet``, ``observations/part-*.parquet``, and ``manifest.json``.

    Rewrites the dataset if the manifest is missing or describes different
    parameters; otherwise leaves existing files alone and returns their paths.
    """
    import pyarrow.parquet as pq

    if size not in SIZES:
        raise ValueError(f"unknown size {size!r}; choose from {sorted(SIZES)}")
    out = Path(out)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest.get("size") == size
            and manifest.get("seed") == seed
            and manifest.get("generator_version") == GENERATOR_VERSION
        ):
            return [out / "stations.parquet", *sorted((out / "observations").glob("*.parquet"))]
    count, days = SIZES[size]
    (out / "observations").mkdir(parents=True, exist_ok=True)
    for old in (out / "observations").glob("*.parquet"):
        old.unlink()
    st = stations(count, seed)
    pq.write_table(_table(st), out / "stations.parquet")
    digest = hashlib.sha256()
    _hash_columns(st, digest)
    paths = [out / "stations.parquet"]
    rows = 0
    for part, first in enumerate(range(0, count, STATIONS_PER_PART)):
        block = range(first, min(first + STATIONS_PER_PART, count))
        pieces = [
            station_observations(int(st["station_id"][i]), float(st["elevation_m"][i]),
                                 str(st["region"][i]), days, seed)
            for i in block
        ]  # fmt: skip
        columns = {k: np.concatenate([p[k] for p in pieces]) for k in OBSERVATION_COLUMNS}
        _hash_columns(columns, digest)
        rows += len(columns["station_id"])
        path = out / "observations" / f"part-{part:04d}.parquet"
        pq.write_table(_table(columns), path, row_group_size=256 * 1024)
        paths.append(path)
    manifest = {
        "dataset": "synthetic-environmental-observations",
        "generator_version": GENERATOR_VERSION,
        "size": size,
        "seed": seed,
        "stations": count,
        "days": days,
        "rows": rows,
        "start": str(START),
        "content_sha256": digest.hexdigest(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Synthetic data generated by course_hpc.observations; not real measurements.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return paths


def content_hash(size: str, seed: int = DEFAULT_SEED) -> str:
    """Hash of the generated values without writing files (for determinism checks)."""
    count, days = SIZES[size]
    st = stations(count, seed)
    digest = hashlib.sha256()
    _hash_columns(st, digest)
    for first in range(0, count, STATIONS_PER_PART):
        block = range(first, min(first + STATIONS_PER_PART, count))
        pieces = [
            station_observations(int(st["station_id"][i]), float(st["elevation_m"][i]),
                                 str(st["region"][i]), days, seed)
            for i in block
        ]  # fmt: skip
        _hash_columns(
            {k: np.concatenate([p[k] for p in pieces]) for k in OBSERVATION_COLUMNS}, digest
        )
    return digest.hexdigest()
