"""Site configuration: partitions, directories, and thread counts live here, not in notebooks.

A site profile is ``profiles/<site>/site.toml``. The active site is chosen by
``COURSE_SITE``; otherwise a Kabré host (``*.cnca``) selects ``kabre`` and
anything else selects ``local``. ``COURSE_DATA_DIR`` overrides the data
directory for any site.
"""

from __future__ import annotations

import getpass
import os
import socket
import tomllib
from functools import cache
from pathlib import Path
from typing import Any


def repository_root() -> Path:
    """The course checkout containing this package (editable install)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "COURSE_PLAN.md").exists() and (parent / "units").is_dir():
            return parent
    raise RuntimeError(
        "course_hpc is not running from a course checkout; set COURSE_REPO to the repository path"
    )


def _root() -> Path:
    return Path(os.environ["COURSE_REPO"]) if "COURSE_REPO" in os.environ else repository_root()


def site_name() -> str:
    if "COURSE_SITE" in os.environ:
        return os.environ["COURSE_SITE"]
    return (
        "kabre"
        if socket.getfqdn().endswith(".cnca") or socket.gethostname().endswith(".cnca")
        else "local"
    )


@cache
def load_site(name: str | None = None) -> dict[str, Any]:
    name = name or site_name()
    path = _root() / "profiles" / name / "site.toml"
    if not path.exists():
        raise FileNotFoundError(f"no site profile {path}; known sites: {known_sites()}")
    with path.open("rb") as f:
        return tomllib.load(f)


def known_sites() -> list[str]:
    return sorted(p.parent.name for p in (_root() / "profiles").glob("*/site.toml"))


def course_home() -> Path:
    """Where generated data, results and caches go (``COURSE_HOME``, else this checkout).

    ``jobs/kabre/setup-ondemand.sh`` and ``jobs/kabre/course-env.sh`` use the
    same default for the kernel caches.
    """
    return Path(os.environ["COURSE_HOME"]) if "COURSE_HOME" in os.environ else _root()


def _expand(template: str) -> Path:
    return Path(
        template.format(
            user=getpass.getuser(), repo=_root(), home=Path.home(), course_home=course_home()
        )
    ).expanduser()


def data_dir() -> Path:
    """Where generated datasets and large inputs live for the current user."""
    if "COURSE_DATA_DIR" in os.environ:
        path = Path(os.environ["COURSE_DATA_DIR"])
    else:
        path = _expand(load_site()["paths"]["data"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def scratch_dir() -> Path:
    """Node-local scratch for chatty writes; copy results back before the job ends."""
    path = _expand(load_site()["paths"]["scratch"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_threads() -> int:
    """Threads to use when a lesson does not set its own count."""
    from course_hpc.envinfo import usable_cpus

    configured = int(load_site().get("cpu", {}).get("default_threads", 0))
    return min(configured, usable_cpus()) if configured > 0 else usable_cpus()


def results_dir() -> Path:
    """Where lessons append measurement records (``COURSE_RESULTS_DIR`` overrides).

    Lessons that analyse records ship their own reference records and only
    *optionally* add a learner's records from here, so no lesson depends on
    another having been run.
    """
    if "COURSE_RESULTS_DIR" in os.environ:
        path = Path(os.environ["COURSE_RESULTS_DIR"])
    else:
        path = _expand(load_site()["paths"].get("results", "{repo}/results"))
    path.mkdir(parents=True, exist_ok=True)
    return path
