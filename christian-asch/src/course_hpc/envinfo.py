"""Collect the hardware, allocation, and software facts a measurement depends on."""

from __future__ import annotations

import os
import platform
import socket
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

# Packages whose versions are recorded when installed. Versions are read from
# distribution metadata so that collecting them never imports (or initialises
# a GPU through) the package itself.
TRACKED_PACKAGES = (
    "numpy",
    "numba",
    "numba-cuda",
    "scipy",
    "polars",
    "pyarrow",
    "duckdb",
    "h5py",
    "dask",
    "mpi4py",
    "cupy-cuda12x",
    "cuda-bindings",
    "jax",
    "jaxlib",
    "flax",
    "torch",
    "optuna",
    "cudf-cu12",
)

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMBA_THREADING_LAYER",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
)

SLURM_VARIABLES = (
    "SLURM_JOB_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NTASKS",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_MEM_PER_NODE",
)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def physical_cores() -> int | None:
    """Count distinct (package, core) pairs; ``None`` if the OS does not say."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return None
    cores: set[tuple[str, str]] = set()
    package = core = None
    for line in text.splitlines():
        if line.startswith("physical id"):
            package = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
        elif not line.strip() and package is not None and core is not None:
            cores.add((package, core))
            package = core = None
    if package is not None and core is not None:
        cores.add((package, core))
    return len(cores) or None


def cpu_cores(cpus: set[int] | None = None) -> dict[int, tuple[int, int]]:
    """Map each logical CPU to its ``(package, core)``; Linux only, else empty.

    Logical CPUs with the same ``(package, core)`` are hardware threads (SMT,
    "hyperthreads") sharing one physical core's execution units and caches.
    """
    if cpus is None:
        cpus = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    topology = {}
    for cpu in sorted(cpus):
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = int((base / "physical_package_id").read_text())
            core = int((base / "core_id").read_text())
        except OSError:
            return {}
        topology[cpu] = (package, core)
    return topology


def usable_cpus() -> int:
    """CPUs this process may run on: the allocation, not the whole node."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def memory_total_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except OSError:
        pass
    return None


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def collect() -> dict[str, Any]:
    """Return a JSON-serialisable description of where and how code is running."""
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical_cores(),
        "usable_cpus": usable_cpus(),
        "usable_cores": len(set(cpu_cores().values())) or None,
        "memory_total_gb": memory_total_gb(),
        "threads_env": {k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ},
        "slurm": {k: os.environ[k] for k in SLURM_VARIABLES if k in os.environ},
        "packages": package_versions(),
    }


def summary_lines(info: dict[str, Any] | None = None) -> list[str]:
    info = collect() if info is None else info
    slurm = info["slurm"]
    allocation = (
        f"Slurm job {slurm['SLURM_JOB_ID']} on {slurm.get('SLURM_JOB_PARTITION', '?')}"
        if "SLURM_JOB_ID" in slurm
        else "not inside a Slurm job"
    )
    lines = [
        f"host        {info['hostname']} ({allocation})",
        f"cpu         {info['cpu_model']}",
        f"cpus        {info['usable_cpus']} usable on {info['usable_cores']} physical cores"
        f" (node: {info['logical_cpus']} logical CPUs, {info['physical_cores']} cores)",
        f"python      {info['python']} at {info['executable']}",
    ]
    if info["threads_env"]:
        settings = ", ".join(f"{k}={v}" for k, v in info["threads_env"].items())
        lines.append(f"threads     {settings}")
    lines.append(
        "packages    " + ", ".join(f"{k} {v}" for k, v in sorted(info["packages"].items()))
    )
    return lines
