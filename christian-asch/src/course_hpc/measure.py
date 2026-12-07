"""Repeatable timing and machine-readable measurement records.

A measurement in this course is a *record*: one JSON object per benchmark
case, stored one per line (JSON Lines). Records carry the samples themselves,
not only a summary, together with the parameters, correctness result, timed
boundary, and environment. Plots and tables are generated from records, so a
figure can always be traced to the runs behind it.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from course_hpc import envinfo

SCHEMA = "course-hpc/measurement/1"

REQUIRED_FIELDS = (
    "schema",
    "case",
    "implementation",
    "params",
    "boundary",
    "repeat",
    "number",
    "warmup",
    "samples_s",
    "environment",
    "recorded_at",
)


@dataclass
class Timing:
    """Result of ``time_call``.

    ``first_call_s`` is the first call, timed alone: it includes one-off costs
    such as JIT compilation, cache warm-up, or memory first-touch. The
    ``samples_s`` are steady-state seconds per call, each the mean of
    ``number`` back-to-back calls.
    """

    samples_s: list[float]
    first_call_s: float | None
    repeat: int
    number: int
    warmup: int
    timer: str = "time.perf_counter"
    gc_disabled: bool = True

    @property
    def median(self) -> float:
        return statistics.median(self.samples_s)

    @property
    def best(self) -> float:
        return min(self.samples_s)

    @property
    def spread(self) -> tuple[float, float]:
        """Inter-quartile range (25th, 75th percentile) of the samples."""
        if len(self.samples_s) < 2:
            return (self.samples_s[0], self.samples_s[0])
        q = statistics.quantiles(self.samples_s, n=4, method="inclusive")
        return (q[0], q[2])

    def describe(self, unit: str = "ms") -> str:
        scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[unit]
        lo, hi = self.spread
        text = (
            f"median {self.median * scale:.3g} {unit}"
            f" (IQR {lo * scale:.3g}-{hi * scale:.3g}, best {self.best * scale:.3g},"
            f" {self.repeat} samples x {self.number} calls)"
        )
        if self.first_call_s is not None:
            text += f"; first call {self.first_call_s * scale:.3g} {unit}"
        return text


def speedup(baseline: Timing, improved: Timing) -> tuple[float, float, float]:
    """Ratio of medians, with a conservative range from the inter-quartile ranges.

    Returns ``(ratio, low, high)``: ``low`` pairs the fast quartile of the
    baseline with the slow quartile of the improved version, ``high`` the
    reverse. A range that includes 1 means the samples do not establish a
    difference.
    """
    b_lo, b_hi = baseline.spread
    i_lo, i_hi = improved.spread
    return baseline.median / improved.median, b_lo / i_hi, b_hi / i_lo


def time_call(
    fn: Callable[[], Any],
    *,
    repeat: int = 7,
    number: int = 1,
    warmup: int = 1,
    sync: Callable[[], Any] | None = None,
    setup: Callable[[], Any] | None = None,
    disable_gc: bool = True,
) -> Timing:
    """Time ``fn()`` with the boundary made explicit.

    - The first call is timed separately and reported as ``first_call_s``; then
      ``warmup - 1`` further untimed calls run. With ``warmup=0`` nothing runs
      before the samples and ``first_call_s`` is ``None``.
    - ``setup`` runs before every sample, outside the timed region (for example
      to reset an input that ``fn`` modifies).
    - ``sync`` runs inside the timed region after the calls, so asynchronous
      work (GPU kernels, JAX dispatch) is included. Without it, an asynchronous
      library is timed only up to the moment work was *queued*.
    - Garbage collection is disabled during samples by default, as in
      ``timeit``; re-enable it if collection is part of what you want measured.
    """
    if repeat < 1 or number < 1 or warmup < 0:
        raise ValueError("need repeat >= 1, number >= 1, warmup >= 0")

    def one_sample(calls: int) -> float:
        if setup is not None:
            setup()
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        if sync is not None:
            sync()
        return time.perf_counter() - start

    gc_was_enabled = gc.isenabled()
    if disable_gc:
        gc.disable()
    try:
        first = one_sample(1) if warmup > 0 else None
        for _ in range(warmup - 1):
            one_sample(1)
        samples = [one_sample(number) / number for _ in range(repeat)]
    finally:
        if gc_was_enabled:
            gc.enable()
    return Timing(
        samples_s=samples,
        first_call_s=first,
        repeat=repeat,
        number=number,
        warmup=warmup,
        # Recorded so that a record shows whether asynchronous work was waited for.
        timer="time.perf_counter + sync" if sync is not None else "time.perf_counter",
        gc_disabled=disable_gc,
    )


def choose_number(fn: Callable[[], Any], target_s: float = 0.02, limit: int = 1_000_000) -> int:
    """Calls per sample so that one sample lasts at least ``target_s``.

    Very short calls are below the timer's useful resolution and are dominated
    by timing overhead; repeating them inside one sample fixes that.
    """
    number = 1
    while number < limit:
        start = time.perf_counter()
        for _ in range(number):
            fn()
        if time.perf_counter() - start >= target_s:
            return number
        number *= 2
    return limit


@dataclass
class Record:
    case: str
    implementation: str
    params: dict[str, Any]
    boundary: str
    timing: Timing
    correct: bool | None = None
    check: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, environment: Mapping[str, Any] | None = None) -> dict[str, Any]:
        t = self.timing
        return {
            "schema": SCHEMA,
            "case": self.case,
            "implementation": self.implementation,
            "params": self.params,
            "boundary": self.boundary,
            "correct": self.correct,
            "check": self.check,
            "repeat": t.repeat,
            "number": t.number,
            "warmup": t.warmup,
            "first_call_s": t.first_call_s,
            "samples_s": t.samples_s,
            "timer": t.timer,
            "gc_disabled": t.gc_disabled,
            "notes": self.notes,
            "extra": self.extra,
            "environment": dict(environment) if environment is not None else envinfo.collect(),
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }


def validate_record(record: Mapping[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in record]
    if missing:
        raise ValueError(f"measurement record is missing {missing}")
    if record["schema"] != SCHEMA:
        raise ValueError(f"unknown record schema {record['schema']!r}")
    if not record["samples_s"]:
        raise ValueError("measurement record has no samples")


def append_records(path: str | Path, records: Iterable[Record | Mapping[str, Any]]) -> Path:
    """Append records to a JSON Lines file, collecting the environment once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    environment = None
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            if isinstance(record, Record):
                environment = environment or envinfo.collect()
                data = record.to_dict(environment)
            else:
                data = dict(record)
            validate_record(data)
            f.write(json.dumps(data, sort_keys=True) + "\n")
    return path


def read_records(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            try:
                validate_record(data)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            records.append(data)
    return records


def summary_rows(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One flat row per record: parameters, median, IQR, first call, host."""
    rows = []
    for r in records:
        t = timing_from_dict(r)
        lo, hi = t.spread
        rows.append(
            {
                "case": r["case"],
                "implementation": r["implementation"],
                **r["params"],
                "median_s": t.median,
                "q1_s": lo,
                "q3_s": hi,
                "best_s": t.best,
                "first_call_s": t.first_call_s,
                "samples": len(t.samples_s),
                "correct": r.get("correct"),
                "host": r["environment"].get("hostname"),
                "usable_cpus": r["environment"].get("usable_cpus"),
            }
        )
    return rows


def timing_from_dict(data: Mapping[str, Any]) -> Timing:
    return Timing(
        samples_s=list(data["samples_s"]),
        first_call_s=data.get("first_call_s"),
        repeat=data["repeat"],
        number=data["number"],
        warmup=data["warmup"],
    )


__all__ = [
    "SCHEMA",
    "Record",
    "Timing",
    "append_records",
    "choose_number",
    "read_records",
    "speedup",
    "summary_rows",
    "time_call",
    "timing_from_dict",
    "validate_record",
]
