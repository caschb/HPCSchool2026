"""Collect the hardware, allocation, and software facts a measurement depends on."""

from __future__ import annotations

import os
import platform
import socket
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

# Versions are read from distribution metadata, so that listing them never
# imports (or initialises a GPU through) the package itself.
TRACKED_PACKAGES = (
    "numpy",
    "torch",
    "triton",
    "jax",
    "jaxlib",
    "flax",
    "optax",
    "matplotlib",
    "mpi4py",
)

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

SLURM_VARIABLES = (
    "SLURM_JOB_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_CPUS_PER_TASK",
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


def usable_cpus() -> int:
    """CPUs this process may run on: the allocation, not the whole node."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str]:
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def accelerators() -> dict[str, list[str]]:
    """Devices of the frameworks that are *already imported* (never imports one)."""
    found: dict[str, list[str]] = {}
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        found["torch"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    jax = sys.modules.get("jax")
    if jax is not None:
        found["jax"] = [f"{d.platform}:{d.device_kind}" for d in jax.devices()]
    return found


def collect() -> dict[str, Any]:
    """Return a JSON-serialisable description of where and how code is running."""
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "usable_cpus": usable_cpus(),
        "threads_env": {k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ},
        "slurm": {k: os.environ[k] for k in SLURM_VARIABLES if k in os.environ},
        "packages": package_versions(),
        "accelerators": accelerators(),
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
        f"cpus        {info['usable_cpus']} usable (node: {info['logical_cpus']} logical CPUs)",
        f"python      {info['python']}",
    ]
    if info["threads_env"]:
        lines.append("threads     " + ", ".join(f"{k}={v}" for k, v in info["threads_env"].items()))
    lines.append(
        "packages    " + ", ".join(f"{k} {v}" for k, v in sorted(info["packages"].items()))
    )
    for framework, devices in info["accelerators"].items():
        lines.append(f"{framework:<11} {', '.join(devices)}")
    return lines
