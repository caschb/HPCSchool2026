"""Block decomposition helpers and an MPI smoke test.

``python -m course_hpc.distributed`` under an MPI launcher checks that every
rank starts, reports where it runs, and that a partitioned reduction of the
heat model's total heat equals the serial value. mpi4py is imported only when
the module runs as a program, so the helpers work without MPI.
"""

from __future__ import annotations

import socket

import numpy as np

from course_hpc import heat


def block_range(n: int, parts: int, index: int) -> tuple[int, int]:
    """Half-open range ``[start, stop)`` of the ``index``-th of ``parts`` near-equal blocks of ``n`` items.

    The first ``n % parts`` blocks get one extra item, so sizes differ by at
    most one and the blocks cover ``range(n)`` exactly, in order.
    """
    if parts < 1 or not 0 <= index < parts:
        raise ValueError(f"need parts >= 1 and 0 <= index < parts, got {parts=}, {index=}")
    base, extra = divmod(n, parts)
    start = index * base + min(index, extra)
    return start, start + base + (1 if index < extra else 0)


def local_interior_sum(u: np.ndarray, parts: int, index: int) -> float:
    """Sum of this block's interior rows (rows 1..n-2 are split between parts)."""
    start, stop = block_range(u.shape[0] - 2, parts, index)
    return float(u[1 + start : 1 + stop, 1:-1].sum(dtype=np.float64))


def ensemble_r_values(members: int) -> np.ndarray:
    """Diffusion numbers of an ensemble, evenly spread over the stable range."""
    return np.linspace(0.05, 0.25, members)


def ensemble_member(n: int, steps: int, r: float) -> float:
    """Total heat after ``steps`` steps from the hot spot: one member's result."""
    return heat.total_heat(heat.run(heat.hot_spot(n), steps, r))


def ensemble_chunk(n: int, steps: int, r_values: list[float]) -> list[float]:
    """Several ensemble members: one task's work in the Dask lesson.

    It lives in this installed package because Dask workers in other processes
    or on other nodes must be able to import every function they run.
    """
    return [ensemble_member(n, steps, r) for r in r_values]


def pingpong(comm, partner: int, sizes: list[int], repeats: int = 20) -> list[tuple[int, float]]:
    """Round trips between this rank and ``partner``; returns (bytes, seconds per one-way message).

    Call on both ranks with each other as ``partner``; the lower rank sends first.
    """
    from mpi4py import MPI

    rank = comm.Get_rank()
    results = []
    for size in sizes:
        buffer = np.zeros(max(size, 1), dtype=np.uint8)[:size]
        comm.Barrier()
        start = MPI.Wtime()
        for _ in range(repeats):
            if rank < partner:
                comm.Send(buffer, dest=partner)
                comm.Recv(buffer, source=partner)
            else:
                comm.Recv(buffer, source=partner)
                comm.Send(buffer, dest=partner)
        results.append((size, (MPI.Wtime() - start) / (2 * repeats)))
    return results


def main() -> int:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    hosts = comm.gather(socket.gethostname(), root=0)

    n = 2049
    u = heat.hot_spot(n)  # every rank builds the same field; only its rows are summed
    h = heat.grid_spacing(n)
    total = comm.allreduce(local_interior_sum(u, size, rank), op=MPI.SUM) * h * h
    serial = heat.total_heat(u)
    agree = comm.allreduce(int(abs(total - serial) <= 1e-12 * abs(serial)), op=MPI.MIN)

    if rank == 0:
        assert hosts is not None
        per_host = {host: hosts.count(host) for host in sorted(set(hosts))}
        print(f"MPI {MPI.Get_library_version().splitlines()[0]}")
        print(f"{size} ranks on {len(per_host)} node(s): {per_host}")
        print(f"partitioned total heat {total:.15f}, serial {serial:.15f}, agree: {bool(agree)}")
    return 0 if agree else 1


if __name__ == "__main__":
    raise SystemExit(main())
