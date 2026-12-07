"""GPU helpers for the CuPy units: device description, event timing, a reference kernel.

Imported only in the ``gpu`` environment (it needs CuPy). Timings use the
same ``Timing`` and record format as the CPU lessons, so GPU and CPU
measurements can be compared and plotted with the same code.

Two clocks matter on a GPU, and lessons report both:

- **device time**, from CUDA events recorded on the stream around the work:
  what the GPU spent, excluding Python and launch overhead on the host;
- **host wall time** with a synchronisation before the clock stops: what the
  program waited for, including launch overhead and, if inside the timed
  region, transfers.

Kernel launches return immediately, so a host clock stopped without
synchronising measures only how long it took to *queue* the work.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import cupy as cp
import numpy as np

from course_hpc.measure import Timing


def device_summary() -> dict[str, Any]:
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    free, total = cp.cuda.runtime.memGetInfo()
    return {
        "name": props["name"].decode(),
        "compute_capability": f"{props['major']}.{props['minor']}",
        "multiprocessors": props["multiProcessorCount"],
        "memory_gib": round(total / 2**30, 1),
        "memory_free_gib": round(free / 2**30, 1),
        "driver": cp.cuda.runtime.driverGetVersion(),
        "runtime": cp.cuda.runtime.runtimeGetVersion(),
        "cupy": cp.__version__,
    }


def summary_line() -> str:
    d = device_summary()
    return (
        f"GPU {d['name']} (compute capability {d['compute_capability']}, {d['multiprocessors']} SMs,"
        f" {d['memory_gib']} GiB, {d['memory_free_gib']} GiB free); driver {d['driver']},"
        f" CUDA runtime {d['runtime']}, CuPy {d['cupy']}"
    )


def time_device(
    fn: Callable[[], Any], *, repeat: int = 20, number: int = 1, warmup: int = 1
) -> Timing:
    """Device time per call from CUDA events around ``number`` back-to-back calls.

    The first call (which includes kernel compilation or module loading) is
    timed separately with events, as ``first_call_s``. Every sample waits for
    its end event, so no sample can overlap the next.
    """
    start, stop = cp.cuda.Event(), cp.cuda.Event()

    def sample(calls: int) -> float:
        start.record()
        for _ in range(calls):
            fn()
        stop.record()
        stop.synchronize()
        return cp.cuda.get_elapsed_time(start, stop) / 1e3 / calls

    first = sample(1) if warmup > 0 else None
    for _ in range(warmup - 1):
        sample(1)
    samples = [sample(number) for _ in range(repeat)]
    return Timing(
        samples, first, repeat, number, warmup, timer="cupy.cuda.Event", gc_disabled=False
    )


def time_host(
    fn: Callable[[], Any], *, repeat: int = 20, warmup: int = 1, sync: bool = True
) -> Timing:
    """Host wall time per call; synchronises the device before stopping the clock unless ``sync=False``.

    ``sync=False`` exists only to demonstrate the mistake it makes.
    """
    device = cp.cuda.Device()

    def sample() -> float:
        device.synchronize()  # nothing earlier may leak into this sample
        t0 = time.perf_counter()
        fn()
        if sync:
            device.synchronize()
        return time.perf_counter() - t0

    first = sample() if warmup > 0 else None
    for _ in range(warmup - 1):
        sample()
    samples = [sample() for _ in range(repeat)]
    timer = "time.perf_counter + synchronize" if sync else "time.perf_counter, NOT synchronised"
    return Timing(samples, first, repeat, 1, warmup, timer=timer, gc_disabled=False)


HEAT_STEP_SOURCE = r"""
// MAP_ROWS: consecutive threadIdx.x take consecutive columns j (contiguous
// addresses). Otherwise consecutive threadIdx.x take consecutive rows i, which
// are n1 * 8 bytes apart. The arithmetic is identical either way.
extern "C" __global__
void heat_step(const double* __restrict__ u, double* __restrict__ out,
               const double r, const int n0, const int n1)
{
#ifdef MAP_ROWS
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
#else
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
#endif
    // The grid of blocks overhangs the array when n is not a multiple of the
    // block size, and boundary points are fixed: those threads do nothing.
    if (i < 1 || i >= n0 - 1 || j < 1 || j >= n1 - 1) return;
    const long c = (long)i * n1 + j;
    out[c] = u[c] + r * (u[c + n1] + u[c - n1] + u[c + 1] + u[c - 1] - 4.0 * u[c]);
}
"""

MAPPINGS = ("rows", "columns")
_heat_kernels: dict[str, cp.RawKernel] = {}


def heat_kernel(mapping: str = "rows") -> cp.RawKernel:
    """The reference float64 heat-step kernel for a thread-to-element mapping, compiled on first use.

    ``"rows"``: threads along x walk along a row (coalesced). ``"columns"``:
    threads along x walk down a column (strided by a whole row).
    """
    if mapping not in MAPPINGS:
        raise ValueError(f"mapping must be one of {MAPPINGS}")
    if mapping not in _heat_kernels:
        options = ("-DMAP_ROWS",) if mapping == "rows" else ()
        _heat_kernels[mapping] = cp.RawKernel(HEAT_STEP_SOURCE, "heat_step", options=options)
    return _heat_kernels[mapping]


def launch_grid(n0: int, n1: int, block: tuple[int, int], mapping: str = "rows") -> tuple[int, int]:
    """Blocks needed to cover an ``n0 x n1`` array with ``block = (bx, by)`` threads.

    With the ``rows`` mapping x covers the columns (n1) and y the rows (n0);
    ``columns`` swaps them. Both round up, so edge blocks may overhang.
    """
    bx, by = block
    nx, ny = (n1, n0) if mapping == "rows" else (n0, n1)
    return (nx + bx - 1) // bx, (ny + by - 1) // by


def heat_step_kernel(
    u: cp.ndarray,
    out: cp.ndarray,
    r: float,
    block: tuple[int, int] = (32, 8),
    mapping: str = "rows",
) -> None:
    """Launch the reference kernel: one heat step from ``u`` into ``out`` (float64, C order)."""
    if u.dtype != cp.float64 or not u.flags.c_contiguous or out.shape != u.shape:
        raise ValueError("expected two C-contiguous float64 arrays of the same shape")
    n0, n1 = u.shape
    heat_kernel(mapping)(
        launch_grid(n0, n1, block, mapping),
        block,
        (u, out, np.float64(r), np.int32(n0), np.int32(n1)),
    )
