"""Load exercise and solution modules by path.

Unit directories have hyphenated names and are not packages, and every unit
has ``exercises/`` and ``solutions/`` folders, so ordinary imports would
collide. Loading by path gives each file a unique module name and re-executes
it on every call, which picks up a learner's edits without restarting the kernel.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def load_module(path: str | Path) -> ModuleType:
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    digest = hashlib.sha1(str(path).encode()).hexdigest()[:10]
    name = f"course_unit_{path.stem}_{digest}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Registered before execution so dataclasses and pickling can find the module.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_missing_solutions_reported: set[str] = set()


def load_solution(filename: str) -> ModuleType:
    """``load_solution("kernels.py")`` loads ``solutions/kernels.py`` of the current unit.

    Learner copies of the course carry no ``solutions/`` until after the
    workshop. Then the learner's ``exercises/<filename>`` stands in, so a lesson
    cell that uses the reference answer still runs once the exercise is done
    (and raises the exercise's ``NotImplementedError`` before that).
    """
    solution = Path("solutions") / filename
    if solution.exists():
        return load_module(solution)
    exercise = Path("exercises") / filename
    if not exercise.exists():
        raise FileNotFoundError(solution.resolve())
    if filename not in _missing_solutions_reported:
        _missing_solutions_reported.add(filename)
        print(f"(no solutions/{filename} in this copy of the course: using exercises/{filename})")
    return load_module(exercise)
