"""Command-line entry points: ``uv run course-dl <command>``."""

from __future__ import annotations

import argparse
import json


def _cmd_env(args: argparse.Namespace) -> int:
    from course_dl import envinfo

    if args.json:
        print(json.dumps(envinfo.collect(), indent=2, sort_keys=True))
    else:
        print("\n".join(envinfo.summary_lines()))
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


def _cmd_data(args: argparse.Namespace) -> int:
    from course_dl import data

    print("MNIST ready in", data.download_mnist())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="course-dl", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="describe hardware, allocation, and package versions")
    env.add_argument("--json", action="store_true")
    env.set_defaults(func=_cmd_env)

    fetch = sub.add_parser("data", help="download MNIST into cache/ (once, 11 MB)")
    fetch.set_defaults(func=_cmd_data)

    kernel = sub.add_parser("install-kernel", help="register this environment's Jupyter kernel")
    kernel.add_argument("--name", required=True)
    kernel.add_argument("--display-name", required=True)
    kernel.add_argument("--env", nargs="*", default=[], metavar="KEY=VALUE")
    kernel.set_defaults(func=_cmd_install_kernel)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
