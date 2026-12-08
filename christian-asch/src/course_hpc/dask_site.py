"""Dask clusters configured from the site profile, so notebooks contain no site settings.

On a Slurm site (``[dask]`` table in ``profiles/<site>/site.toml``) workers are
batch jobs started by dask-jobqueue; elsewhere a ``LocalCluster`` uses this
machine. Either way the caller gets a cluster and a matching client.

Slurm-backed workers run the same Python environment as the caller
(``sys.executable``), so the environment must be on storage every node sees.
Workers spill to node-local scratch, never to the shared filesystem.
"""

from __future__ import annotations

import os
import sys
from typing import Any

from course_hpc.config import load_site, results_dir, scratch_dir


def make_cluster(
    workers: int = 2,
    cores_per_worker: int = 4,
    memory_gb_per_worker: int = 8,
    walltime: str = "00:30:00",
    local: bool = False,
    processes_per_worker: int = 1,
    **overrides: Any,
):
    """Return ``(cluster, client)`` with ``workers`` workers started (or requested).

    For Slurm, each worker is one job with ``cores_per_worker`` cores, split
    evenly between ``processes_per_worker`` worker processes, each with
    ``cores_per_worker // processes_per_worker`` threads; ``overrides`` are
    passed to ``SLURMCluster``. ``local=True`` always uses this machine (inside
    a cluster job: the job's own CPUs), with the same processes and threads.
    Code that holds the GIL, such as a Python training loop, needs one
    process per core; the scheduler counts every process as a worker.
    """
    from dask.distributed import Client

    if processes_per_worker < 1 or cores_per_worker % processes_per_worker:
        raise ValueError(f"{cores_per_worker=} must be a multiple of {processes_per_worker=}")
    threads_per_process = cores_per_worker // processes_per_worker
    site = load_site()
    settings = site.get("dask", {})
    if local or settings.get("backend") != "slurm":
        from dask.distributed import LocalCluster

        cluster = LocalCluster(
            n_workers=workers * processes_per_worker,
            threads_per_worker=threads_per_process,
            memory_limit=f"{memory_gb_per_worker / processes_per_worker:g}GB",
            local_directory=str(scratch_dir() / "dask"),
            dashboard_address=":0",  # any free port: several learners may share a node
            **overrides,
        )
        return cluster, Client(cluster)

    from dask_jobqueue import SLURMCluster

    threads = str(threads_per_process)
    options: dict[str, Any] = {
        "queue": settings["partition"],
        "cores": cores_per_worker,
        "processes": processes_per_worker,
        "memory": f"{memory_gb_per_worker}GB",
        "walltime": walltime,
        "python": sys.executable,
        # Node-local scratch for spilled data: the shared filesystem is slow
        # for many small writes and is shared by everyone.
        "local_directory": settings.get("local_directory", "/tmp/$USER/dask"),
        # Logs must be on storage every node sees: Slurm opens a worker's log
        # file on the node the worker lands on, and a node-local path that
        # exists only where the scheduler runs makes the worker job fail at once.
        "log_directory": str(results_dir() / "dask-logs"),
        "job_extra_directives": list(settings.get("job_extra_directives", [])),
        "job_script_prologue": [
            # Thread pools inside each worker process match its share of the cores.
            f"export OMP_NUM_THREADS={threads} NUMBA_NUM_THREADS={threads} OPENBLAS_NUM_THREADS={threads}",
            "unset PYTHONPATH",
        ],
        "scheduler_options": {"interface": settings["interface"]}
        if settings.get("interface")
        else {},
    }
    options.update(overrides)
    # Workers are started with sbatch from inside this (notebook) job: drop the
    # job's own SLURM_* variables so they do not leak into the worker jobs.
    for key in [k for k in os.environ if k.startswith("SLURM_")]:
        os.environ.pop(key)
    cluster = SLURMCluster(**options)
    cluster.scale(jobs=workers)
    return cluster, Client(cluster)
