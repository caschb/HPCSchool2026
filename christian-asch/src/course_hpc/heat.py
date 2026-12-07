"""Two-dimensional heat diffusion on the unit square: the course's shared grid model.

The model is the explicit (FTCS) finite-difference scheme

    u_new[i, j] = u[i, j] + r * (u[i+1, j] + u[i-1, j] + u[i, j+1] + u[i, j-1] - 4 u[i, j])

on an ``n x n`` grid that includes the boundary, with ``u = 0`` held on the
boundary (Dirichlet). ``r = alpha * dt / h**2`` with ``h = 1 / (n - 1)``; the
scheme is stable for ``r <= 0.25``.

Correctness references do not depend on any implementation in this module:
for the initial condition ``sin(pi x) sin(pi y)`` the discrete scheme multiplies
the field by the same factor ``g = 1 - 8 r sin(pi h / 2)**2`` at every step, so
the exact discrete answer after ``k`` steps is ``g**k * u0`` up to rounding.
That checks the arithmetic of an implementation. ``continuous_solution`` gives
the PDE solution, which differs by the discretization error and checks the model.

Step functions write the interior of ``out`` and leave its boundary untouched;
``run`` initialises both buffers' boundaries from ``u0`` and swaps them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict, cast

import numpy as np
from numpy.typing import DTypeLike, NDArray

STABILITY_LIMIT = 0.25
DEFAULT_R = 0.2

Array = NDArray[np.floating]
StepInto = Callable[[Array, Array, float], None]


class Tolerance(TypedDict):
    rtol: float
    atol: float


def grid_spacing(n: int) -> float:
    if n < 3:
        raise ValueError(f"need at least 3 points per side to have an interior, got n={n}")
    return 1.0 / (n - 1)


def coordinates(n: int, dtype: DTypeLike = np.float64) -> tuple[Array, Array]:
    """Return ``(x, y)`` arrays of shape ``(n, n)``; axis 0 is x, axis 1 is y."""
    x = np.linspace(0.0, 1.0, n, dtype=dtype)
    return np.meshgrid(x, x, indexing="ij")


def _zero_boundary(u: Array) -> Array:
    u[0, :] = 0
    u[-1, :] = 0
    u[:, 0] = 0
    u[:, -1] = 0
    return u


def sine_mode(n: int, dtype: DTypeLike = np.float64) -> Array:
    """Initial condition with a known exact solution, peak value 1 at the centre."""
    grid_spacing(n)
    # Evaluate in float64 and round once, so float32 runs start from the
    # correctly rounded field rather than from float32 trigonometry.
    x, y = coordinates(n, np.float64)
    u = np.sin(np.pi * x) * np.sin(np.pi * y)
    # sin(pi * 1.0) is about 1.2e-16, not 0; the boundary condition is exact zero.
    return _zero_boundary(u).astype(dtype)


def hot_spot(n: int, dtype: DTypeLike = np.float64, width: float = 0.08) -> Array:
    """A Gaussian off-centre hot spot: visually clearer, no closed-form solution."""
    grid_spacing(n)
    x, y = coordinates(n, np.float64)
    u = np.exp(-((x - 0.35) ** 2 + (y - 0.6) ** 2) / (2 * width**2))
    return _zero_boundary(u).astype(dtype)


def amplification_factor(n: int, r: float = DEFAULT_R) -> float:
    h = grid_spacing(n)
    return 1.0 - 8.0 * r * np.sin(np.pi * h / 2.0) ** 2


def exact_discrete(
    n: int, steps: int, r: float = DEFAULT_R, dtype: DTypeLike = np.float64
) -> Array:
    """Exact result of ``steps`` FTCS steps from ``sine_mode(n)``, computed in float64."""
    g = amplification_factor(n, r)
    return (g**steps * sine_mode(n, np.float64)).astype(dtype)


def continuous_solution(n: int, steps: int, r: float = DEFAULT_R) -> Array:
    """PDE solution at the time reached by ``steps`` steps (alpha = 1)."""
    h = grid_spacing(n)
    t = steps * r * h**2
    return np.exp(-2.0 * np.pi**2 * t) * sine_mode(n, np.float64)


def check_stability(r: float) -> None:
    if not 0 < r <= STABILITY_LIMIT:
        raise ValueError(f"r={r} is outside the stable range 0 < r <= {STABILITY_LIMIT}")


def step_python(u: Array, out: Array, r: float) -> None:
    """Reference loop: one Python-level operation per grid point. Small grids only."""
    n0, n1 = u.shape
    for i in range(1, n0 - 1):
        for j in range(1, n1 - 1):
            out[i, j] = u[i, j] + r * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


def step_numpy(u: Array, out: Array, r: float) -> None:
    """Whole-array slicing. Each arithmetic operator allocates a temporary array."""
    c = u[1:-1, 1:-1]
    out[1:-1, 1:-1] = c + r * (u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - 4.0 * c)


def advance(
    a: Array, b: Array, steps: int, r: float = DEFAULT_R, step: StepInto = step_numpy
) -> Array:
    """Step back and forth between two buffers; return the one holding the result.

    Both buffers must already contain the same fixed boundary. Benchmarks use
    this to keep buffer allocation out of the timed region: where large arrays
    land in memory depends on the allocation history of the process, and that
    can change the timing of a cache-sensitive kernel.
    """
    check_stability(r)
    if steps < 0:
        raise ValueError("steps must be non-negative")
    # Python floats are float64; passing one to a float32 kernel would promote
    # the arithmetic in some implementations (Numba) and not in others (NumPy).
    # So r is passed as a scalar of the grid's dtype, which every step function
    # accepts where it accepts a float.
    r_typed = cast(float, a.dtype.type(r))
    for _ in range(steps):
        step(a, b, r_typed)
        a, b = b, a
    return a


def run(u0: Array, steps: int, r: float = DEFAULT_R, step: StepInto = step_numpy) -> Array:
    """Advance ``u0`` by ``steps`` steps with ``step``; ``u0`` is not modified."""
    # The copy of u0 in the second buffer supplies the fixed boundary.
    return advance(u0.copy(), u0.copy(), steps, r, step)


def total_heat(u: Array) -> float:
    """Integral of ``u`` over the square by the trapezoidal rule (boundary is zero)."""
    h = grid_spacing(u.shape[0])
    return float(u[1:-1, 1:-1].sum(dtype=np.float64) * h * h)


def default_tolerance(dtype: DTypeLike) -> Tolerance:
    """Tolerances for comparing an implementation with ``exact_discrete``.

    The field is O(1), so the absolute tolerance is relative to the peak.
    Rounding error grows with the number of steps; these values cover the
    grid sizes and step counts used in the lessons (up to a few thousand steps)
    with a wide margin while still catching an indexing or coefficient error,
    which produces errors of order 1e-3 or larger after a few steps.
    """
    if np.dtype(dtype) == np.float32:
        return {"rtol": 0.0, "atol": 2e-4}
    return {"rtol": 0.0, "atol": 1e-11}
