"""Command-line entry points: ``uv run course-hpc <command>``.

Batch jobs call these entry points rather than notebooks, so the same code runs
interactively in Jupyter and unattended under Slurm.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HEAT_IMPLEMENTATIONS = ("python", "numpy", "numba", "numba-parallel", "numba-parallel-loop")


def _cmd_env(args: argparse.Namespace) -> int:
    from course_hpc import envinfo

    if args.json:
        print(json.dumps(envinfo.collect(), indent=2, sort_keys=True))
    else:
        print("\n".join(envinfo.summary_lines()))
    return 0


def _heat_runner(implementation: str):
    """Return ``advance(a, b, steps, r)`` for the implementation: steps two given buffers."""
    from course_hpc import heat

    if implementation == "python":
        return lambda a, b, steps, r: heat.advance(a, b, steps, r, heat.step_python)
    if implementation == "numpy":
        return lambda a, b, steps, r: heat.advance(a, b, steps, r, heat.step_numpy)
    from course_hpc import heat_numba

    if implementation == "numba":
        return lambda a, b, steps, r: heat.advance(a, b, steps, r, heat_numba.step_numba)
    if implementation == "numba-parallel":
        return lambda a, b, steps, r: heat.advance(a, b, steps, r, heat_numba.step_numba_parallel)
    if implementation == "numba-parallel-loop":
        # Allocates its own buffers inside the compiled function.
        return lambda a, b, steps, r: heat_numba.run_numba_parallel(a, steps, a.dtype.type(r))
    raise ValueError(f"unknown implementation {implementation!r}")


def _cmd_bench_heat(args: argparse.Namespace) -> int:
    import numpy as np

    from course_hpc import checks, heat
    from course_hpc.measure import Record, append_records, time_call

    if args.threads is not None and args.implementation.startswith("numba"):
        import numba

        numba.set_num_threads(args.threads)
    dtype = np.dtype(args.dtype)
    status = 0
    records = []
    for n in args.n:
        u0 = heat.sine_mode(n, dtype)
        runner = _heat_runner(args.implementation)
        # Buffers are allocated once, outside the timed region; `setup` restores
        # the initial field before every sample so each sample does the same work.
        a, b = u0.copy(), u0.copy()

        def reset(a=a, u0=u0) -> None:
            np.copyto(a, u0)

        result = runner(a, b, args.steps, args.r).copy()
        check = checks.compare(
            result,
            heat.exact_discrete(n, args.steps, args.r, dtype),
            **heat.default_tolerance(dtype),
        )
        if not check.passed:
            print(f"n={n}: INCORRECT: {check.message}", file=sys.stderr)
            status = 1
        timing = time_call(
            lambda runner=runner, a=a, b=b: runner(a, b, args.steps, args.r),
            repeat=args.repeat,
            warmup=args.warmup,
            setup=reset,
        )
        threads = args.threads
        if threads is None and args.implementation.startswith("numba"):
            import numba

            threads = numba.get_num_threads()
        params = {"n": n, "steps": args.steps, "r": args.r, "dtype": dtype.name,
                  "threads": threads if threads is not None else 1}  # fmt: skip
        record = Record(
            case="heat-2d",
            implementation=args.implementation,
            params=params,
            boundary="heat.advance over two preallocated buffers (all steps); excludes "
            "allocation, initial condition, and correctness check",
            timing=timing,
            correct=check.passed,
            check=check.as_dict(),
            notes=args.notes,
        )
        records.append(record)
        print(f"{args.implementation} n={n} threads={params['threads']}: {timing.describe()}")
    if args.out:
        path = append_records(args.out, records)
        print(f"appended {len(records)} record(s) to {path}")
    return status


def _cmd_bench_bandwidth(args: argparse.Namespace) -> int:
    import numba

    from course_hpc import bandwidth
    from course_hpc.measure import Record, append_records, time_call

    records = []
    size = args.mib * 2**20 // 8
    a, b, c = bandwidth.arrays(size)
    for threads in args.threads:
        numba.set_num_threads(threads)
        timing = time_call(lambda: bandwidth.triad(a, b, c, 3.0), repeat=args.repeat, warmup=2)
        correct = bool(a[0] == 7.0 and a[-1] == 7.0)
        gbs = bandwidth.triad_bytes(size) / timing.median / 1e9
        records.append(
            Record(
                case="triad-bandwidth",
                implementation="numba-triad",
                params={"mib_per_array": args.mib, "threads": threads},
                boundary="one triad a = b + s*c over all elements; counted bytes 3*8*size",
                timing=timing,
                correct=correct,
                extra={"gb_per_s_median": gbs},
                notes=args.notes,
            )
        )
        print(f"triad threads={threads}: {gbs:.1f} GB/s ({timing.describe()})")
    if args.out:
        append_records(args.out, records)
    return 0


def weak_scaling_size(base_n: int, threads: int) -> int:
    """Grid size whose interior has ``threads`` times the interior cells of ``base_n``."""
    return 2 + round((base_n - 2) * threads**0.5)


def _cmd_scaling_sweep(args: argparse.Namespace) -> int:
    """Strong scaling, weak scaling, and triad bandwidth for the same thread counts."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    common = {"steps": args.steps, "r": 0.2, "dtype": "float64", "repeat": args.repeat,
              "warmup": 1, "notes": args.notes}  # fmt: skip
    status = 0
    for threads in args.threads:
        strong = argparse.Namespace(implementation="numba-parallel", n=args.strong_n, threads=threads,
                                    out=str(out / "strong.jsonl"), **common)  # fmt: skip
        weak = argparse.Namespace(implementation="numba-parallel",
                                  n=[weak_scaling_size(args.weak_base_n, threads)], threads=threads,
                                  out=str(out / "weak.jsonl"), **common)  # fmt: skip
        status |= _cmd_bench_heat(strong)
        status |= _cmd_bench_heat(weak)
    bandwidth = argparse.Namespace(threads=args.threads, mib=args.mib, repeat=args.repeat,
                                   out=str(out / "bandwidth.jsonl"), notes=args.notes)  # fmt: skip
    status |= _cmd_bench_bandwidth(bandwidth)
    return status


def _cmd_submit(args: argparse.Namespace) -> int:
    from course_hpc.slurm import submit

    print(submit(args.sbatch_args))
    return 0


def _cmd_data(args: argparse.Namespace) -> int:
    from course_hpc import observations
    from course_hpc.config import data_dir

    out = Path(args.out) if args.out else data_dir() / "observations" / args.size
    paths = observations.write_dataset(out, size=args.size, seed=args.seed)
    for p in paths:
        print(p)
    return 0


def _cmd_install_kernel(args: argparse.Namespace) -> int:
    """Register this environment as a Jupyter kernel, with environment variables baked in.

    A Jupyter kernel started by Open OnDemand does not source the batch
    templates' settings, so variables a lesson depends on must live in the
    kernelspec itself.
    """
    from ipykernel.kernelspec import install

    env = dict(item.split("=", 1) for item in args.env)
    path = install(
        user=True, kernel_name=args.name, display_name=args.display_name, env=env or None
    )
    print(f"installed kernel {args.name!r} in {path}" + (f" with {sorted(env)}" if env else ""))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="course-hpc", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="describe hardware, allocation, and package versions")
    env.add_argument("--json", action="store_true")
    env.set_defaults(func=_cmd_env)

    bench = sub.add_parser("bench-heat", help="check and time a heat-equation implementation")
    bench.add_argument("implementation", choices=HEAT_IMPLEMENTATIONS)
    bench.add_argument("--n", type=int, nargs="+", default=[256], help="grid points per side")
    bench.add_argument("--steps", type=int, default=100)
    bench.add_argument("--r", type=float, default=0.2)
    bench.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    bench.add_argument("--threads", type=int, default=None, help="Numba threads")
    bench.add_argument("--repeat", type=int, default=7)
    bench.add_argument("--warmup", type=int, default=1)
    bench.add_argument("--out", help="append records to this JSON Lines file")
    bench.add_argument("--notes", default=os.environ.get("COURSE_NOTES", ""))
    bench.set_defaults(func=_cmd_bench_heat)

    bw = sub.add_parser("bench-bandwidth", help="STREAM-style triad memory bandwidth")
    bw.add_argument("--threads", type=int, nargs="+", default=[1])
    bw.add_argument("--mib", type=int, default=512, help="MiB per array (3 arrays)")
    bw.add_argument("--repeat", type=int, default=9)
    bw.add_argument("--out")
    bw.add_argument("--notes", default=os.environ.get("COURSE_NOTES", ""))
    bw.set_defaults(func=_cmd_bench_bandwidth)

    sweep = sub.add_parser(
        "scaling-sweep", help="strong/weak scaling of the parallel heat step plus bandwidth"
    )
    sweep.add_argument("--threads", type=int, nargs="+", required=True)
    sweep.add_argument("--strong-n", type=int, nargs="+", default=[1024, 4096])
    sweep.add_argument(
        "--weak-base-n",
        type=int,
        default=2050,
        help="1-thread weak-scaling grid; keep it larger than the caches",
    )
    sweep.add_argument("--steps", type=int, default=20)
    sweep.add_argument("--repeat", type=int, default=7)
    sweep.add_argument("--mib", type=int, default=512)
    sweep.add_argument("--out", required=True, help="directory for strong/weak/bandwidth .jsonl")
    sweep.add_argument("--notes", default=os.environ.get("COURSE_NOTES", ""))
    sweep.set_defaults(func=_cmd_scaling_sweep)

    data = sub.add_parser("data", help="generate the deterministic observations dataset")
    data.add_argument("--size", default="small", choices=["tiny", "small", "medium", "large"])
    data.add_argument("--seed", type=int, default=20261005)
    data.add_argument("--out")
    data.set_defaults(func=_cmd_data)

    kernel = sub.add_parser("install-kernel", help="register this environment's Jupyter kernel")
    kernel.add_argument("--name", required=True)
    kernel.add_argument("--display-name", required=True)
    kernel.add_argument("--env", nargs="*", default=[], metavar="KEY=VALUE")
    kernel.set_defaults(func=_cmd_install_kernel)

    submit = sub.add_parser("submit", help="sbatch without inherited SLURM_* variables")
    submit.add_argument("sbatch_args", nargs=argparse.REMAINDER)
    submit.set_defaults(func=_cmd_submit)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
