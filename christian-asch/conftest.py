"""Shared pytest options for unit exercise checks.

Unit checks live in ``units/<id>/checks/`` and test whichever version of an
exercise file is selected:

    uv run pytest units/01-cpu-numba                      # reference solutions (default)
    uv run pytest units/01-cpu-numba --target exercises   # a learner's work in progress

Learner copies of the course carry no ``solutions/`` until after the workshop;
there the default is the learner's ``exercises/``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from course_hpc.units import load_module


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--target",
        choices=["solutions", "exercises"],
        default=None,
        help="which folder of a unit the exercise checks import (default: solutions when present)",
    )


@pytest.fixture
def unit_target(request: pytest.FixtureRequest) -> str:
    """The folder of the unit under check whose files the checks test."""
    target = request.config.getoption("--target")
    if target is None:
        unit_dir = Path(request.path).parent.parent
        target = "solutions" if (unit_dir / "solutions").is_dir() else "exercises"
    return target


@pytest.fixture
def unit_module(request: pytest.FixtureRequest, unit_target: str) -> Callable[[str], ModuleType]:
    """``unit_module("kernels.py")`` loads ``<unit>/<target>/kernels.py``."""
    unit_dir = Path(request.path).parent.parent
    target = unit_target

    def load(filename: str) -> ModuleType:
        return load_module(unit_dir / target / filename)

    return load
