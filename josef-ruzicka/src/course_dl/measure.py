"""Repeatable timing and machine-readable measurement records.

The API follows ``course_hpc.measure`` of the JAX session (Christian Asch, MIT
license), reduced to what this session needs, so that learners meet the same
vocabulary: a first call reported apart (compilation, cache warm-up), then the
median and inter-quartile range of repeated steady-state samples.

A measurement here is a *record*: one JSON object per line, with the samples
themselves, the parameters, the timed boundary, and the environment. The Flax
lesson reads the records the PyTorch lesson wrote, so a comparison can always
be traced to the runs behind it.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from course_dl import envinfo

SCHEMA = "course-dl/measurement/1"


@dataclass
class Timing:
    """Result of ``time_call``.

    ``first_call_s`` is the first call, timed alone: it includes one-off costs
    such as JIT compilation, cuDNN/cuBLAS initialisation, or memory first-touch.
    ``samples_s`` are steady-state seconds per call.
    """

    samples_s: list[float]
    first_call_s: float | None
    repeat: int
    number: int
    warmup: int
    timer: str = "time.perf_counter"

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
    """Ratio of medians with a conservative range from the inter-quartile ranges.

    A range that includes 1 means the samples do not establish a difference.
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
) -> Timing:
    """Time ``fn()`` with the boundary made explicit.

    - The first call is timed separately (``first_call_s``); ``warmup - 1``
      further untimed calls follow. With ``warmup=0`` nothing runs before the
      samples.
    - ``sync`` runs inside the timed region after the calls, so asynchronous
      work (CUDA kernels, JAX dispatch) is included. Without it an asynchronous
      library is timed only up to the moment work was *queued*. In JAX you can
      also call ``.block_until_ready()`` inside ``fn``.
    - Garbage collection is disabled during samples, as in ``timeit``.
    """
    if repeat < 1 or number < 1 or warmup < 0:
        raise ValueError("need repeat >= 1, number >= 1, warmup >= 0")

    def one_sample(calls: int) -> float:
        start = time.perf_counter()
        for _ in range(calls):
            fn()
        if sync is not None:
            sync()
        return time.perf_counter() - start

    gc_was_enabled = gc.isenabled()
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
        timer="time.perf_counter + sync" if sync is not None else "time.perf_counter",
    )


def append_record(
    path: str | Path,
    *,
    case: str,
    implementation: str,
    params: dict[str, Any],
    boundary: str,
    timing: Timing,
    correct: bool | None = None,
    metrics: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Append one measurement record to a JSON Lines file and return it."""
    record = {
        "schema": SCHEMA,
        "case": case,
        "implementation": implementation,
        "params": params,
        "boundary": boundary,
        "correct": correct,
        "metrics": metrics or {},
        "repeat": timing.repeat,
        "number": timing.number,
        "warmup": timing.warmup,
        "first_call_s": timing.first_call_s,
        "samples_s": timing.samples_s,
        "timer": timing.timer,
        "notes": notes,
        "environment": envinfo.collect(),
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def read_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            data = json.loads(line)
            if data.get("schema") != SCHEMA or not data.get("samples_s"):
                raise ValueError(f"{path}:{number}: not a {SCHEMA} record with samples")
            records.append(data)
    return records


def median_s(record: dict[str, Any]) -> float:
    return statistics.median(record["samples_s"])
