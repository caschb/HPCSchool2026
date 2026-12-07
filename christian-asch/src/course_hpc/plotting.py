"""Benchmark figures generated from measurement records.

Every figure shows the individual samples (not only a bar), keeps one-off first
calls visually separate from steady state, and labels the host it ran on, so
a reader can judge spread and provenance without opening the records.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from course_hpc.measure import timing_from_dict

Records = Sequence[Mapping[str, Any]]

STEADY_COLOR = "#2a6fbb"
FIRST_CALL_COLOR = "#c8553d"
IDEAL_COLOR = "#7a7a7a"


def _hosts(records: Records) -> str:
    hosts = sorted({str(r["environment"].get("hostname", "?")) for r in records})
    return ", ".join(hosts)


def pool_repeats(records: Iterable[Mapping[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    """Merge records that agree on all ``keys`` by pooling their samples.

    A key is looked up in the record itself (``implementation``) or else in its
    ``params`` (``n``, ``threads``).

    Reference measurements repeat each configuration in several fresh
    processes, because some variation (for example where large arrays land in
    memory) only shows up between processes. Pooling keeps that variation in
    the spread instead of hiding it in a single process's samples.
    """
    pooled: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        key = tuple(r[k] if k in r else r["params"][k] for k in keys)
        if key not in pooled:
            pooled[key] = {**r, "samples_s": list(r["samples_s"]), "processes": 1}
        else:
            merged = pooled[key]
            merged["samples_s"] = merged["samples_s"] + list(r["samples_s"])
            merged["repeat"] = len(merged["samples_s"])
            merged["processes"] += 1
    return list(pooled.values())


def plot_timings(
    records: Records,
    *,
    label: str = "implementation",
    ax: Axes | None = None,
    unit: str = "ms",
    show_first_call: bool = True,
) -> Axes:
    """Strip plot of steady-state samples per record with the first call marked.

    ``label`` names a key of the record (``implementation``) or of its
    ``params`` (``n``, ``threads``) used for the categories on the x axis.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    scale = {"s": 1.0, "ms": 1e3, "us": 1e6}[unit]
    rng = np.random.default_rng(0)  # jitter only; fixed so the figure is reproducible
    names = []
    for x, record in enumerate(records):
        t = timing_from_dict(record)
        names.append(str(record.get(label, record["params"].get(label, "?"))))
        samples = np.asarray(t.samples_s) * scale
        jitter = rng.uniform(-0.12, 0.12, samples.size)
        ax.scatter(x + jitter, samples, s=14, color=STEADY_COLOR, alpha=0.7, linewidths=0,
                   label="steady-state samples" if x == 0 else None)  # fmt: skip
        ax.hlines(t.median * scale, x - 0.25, x + 0.25, color=STEADY_COLOR, linewidth=2,
                  label="median" if x == 0 else "_nolegend_")  # fmt: skip
        if show_first_call and t.first_call_s is not None:
            ax.scatter([x + 0.3], [t.first_call_s * scale], marker="D", s=30,
                       facecolors="none", edgecolors=FIRST_CALL_COLOR,
                       label="first call (incl. compilation)" if x == 0 else None)  # fmt: skip
    ax.set_xticks(range(len(names)), names)
    ax.set_yscale("log")
    ax.set_ylabel(f"time per call ({unit}, log scale)")
    ax.set_title(f"{records[0]['case']} on {_hosts(records)}", fontsize="medium")
    ax.legend(fontsize="small", frameon=False)
    ax.grid(axis="y", which="both", alpha=0.3)
    return ax


def plot_scaling(
    records: Iterable[Mapping[str, Any]],
    *,
    workers: str = "threads",
    group: str = "n",
    fig: Figure | None = None,
) -> Figure:
    """Strong-scaling speedup and parallel efficiency, one line per ``group`` value.

    Speedup is relative to the median at the smallest worker count in the same
    group, so every line starts at 1 and the reference is visible in the data.
    Error bars span the inter-quartile range of the samples.
    """
    import matplotlib.pyplot as plt

    records = pool_repeats(records, (group, workers))
    if fig is None:
        fig = plt.figure(figsize=(10, 4), layout="constrained")
    ax_speed, ax_eff = fig.subplots(1, 2)
    by_group: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_group[r["params"][group]].append(r)
    max_ratio = 1.0
    for value, rs in sorted(by_group.items()):
        rs = sorted(rs, key=lambda r: r["params"][workers])
        p = np.array([r["params"][workers] for r in rs], dtype=float)
        timings = [timing_from_dict(r) for r in rs]
        median = np.array([t.median for t in timings])
        lo = np.array([t.spread[0] for t in timings])
        hi = np.array([t.spread[1] for t in timings])
        ratio = p / p[0]
        speedup = median[0] / median
        err = np.vstack([speedup - median[0] / hi, median[0] / lo - speedup])
        ax_speed.errorbar(p, speedup, yerr=err, marker="o", capsize=3, label=f"{group}={value}")
        ax_eff.plot(p, speedup / ratio, marker="o", label=f"{group}={value}")
        max_ratio = max(max_ratio, float(ratio.max()))
    smallest = min(r["params"][workers] for r in records)
    ideal = np.linspace(1.0, max_ratio, 50)
    ax_speed.plot(ideal * smallest, ideal, linestyle="--", color=IDEAL_COLOR, label="ideal")
    ax_eff.axhline(1.0, linestyle="--", color=IDEAL_COLOR)
    ax_speed.set(xlabel=workers, ylabel=f"speedup vs {workers}={smallest}")
    ax_eff.set(xlabel=workers, ylabel="parallel efficiency", ylim=(0, 1.2))
    for ax in (ax_speed, ax_eff):
        ax.grid(alpha=0.3)
        ax.legend(fontsize="small", frameon=False)
    fig.suptitle(f"{records[0]['case']} on {_hosts(records)}", fontsize="medium")
    return fig
