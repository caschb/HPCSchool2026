"""Correctness checks that explain *how* a result is wrong, not only that it is."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Comparison:
    passed: bool
    shape_ok: bool
    dtype_ok: bool
    finite: bool
    max_abs_error: float
    max_rel_error: float
    worst_index: tuple[int, ...] | None
    rtol: float
    atol: float
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "max_abs_error": self.max_abs_error,
            "max_rel_error": self.max_rel_error,
            "rtol": self.rtol,
            "atol": self.atol,
        }


def compare(
    actual: ArrayLike,
    expected: ArrayLike,
    *,
    rtol: float = 1e-12,
    atol: float = 0.0,
    check_dtype: bool = True,
) -> Comparison:
    """Compare arrays elementwise with ``|a - e| <= atol + rtol * |e|``.

    Shape, dtype, and non-finite values are reported separately because each
    points to a different kind of bug: indexing, precision, or instability.
    """
    a = np.asarray(actual)
    e = np.asarray(expected)
    shape_ok = a.shape == e.shape
    dtype_ok = (a.dtype == e.dtype) or not check_dtype
    if not shape_ok:
        return Comparison(
            False, False, dtype_ok, False, np.inf, np.inf, None, rtol, atol,
            f"shape {a.shape} does not match expected {e.shape}",
        )  # fmt: skip
    finite = bool(np.all(np.isfinite(a)))
    diff = np.abs(a.astype(np.float64) - e.astype(np.float64))
    scale = np.abs(e.astype(np.float64))
    if diff.size:
        flat = int(np.argmax(diff - (atol + rtol * scale)))
        worst = tuple(int(i) for i in np.unravel_index(flat, diff.shape))
        max_abs = float(diff.max())
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(scale > 0, diff / scale, np.where(diff > 0, np.inf, 0.0))
        max_rel = float(rel.max())
    else:
        worst, max_abs, max_rel = None, 0.0, 0.0
    within = bool(np.all(diff <= atol + rtol * scale)) and finite
    passed = within and dtype_ok
    problems = []
    if not finite:
        problems.append("result contains NaN or inf")
    if not dtype_ok:
        problems.append(f"dtype {a.dtype} differs from expected {e.dtype}")
    if not within and finite:
        problems.append(
            f"max abs error {max_abs:.3e} at index {worst} exceeds atol={atol:g} + rtol={rtol:g}*|expected|"
        )
    message = (
        "; ".join(problems)
        if problems
        else f"OK: max abs error {max_abs:.3e}, max rel error {max_rel:.3e}"
    )
    return Comparison(
        passed, shape_ok, dtype_ok, finite, max_abs, max_rel, worst, rtol, atol, message
    )


def assert_matches(actual: ArrayLike, expected: ArrayLike, **kwargs: Any) -> Comparison:
    result = compare(actual, expected, **kwargs)
    if not result.passed:
        raise AssertionError(result.message)
    return result
