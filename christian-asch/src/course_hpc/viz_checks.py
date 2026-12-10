"""Technical checks shared by the visualization notebook and unit tests."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def _axes(fig: Figure):
    assert isinstance(fig, Figure), (
        f"thermal_figure debe devolver una Figure de Matplotlib (recibimos {type(fig).__name__})"
    )
    assert len(fig.axes) == 1, f"Se espera un panel (hay {len(fig.axes)})"
    return fig.axes[0]


def _titles(fig: Figure) -> list[str]:
    ax = _axes(fig)
    return [ax.get_title(loc) for loc in ("left", "center", "right")] + [fig.get_suptitle()]


def check_bars(fig: Figure, cr) -> None:
    ax = _axes(fig)
    bars = sorted(
        (patch for patch in ax.patches if isinstance(patch, Rectangle)),
        key=lambda bar: bar.get_x() + bar.get_width() / 2,
    )
    table = cr.sort_values("year")
    assert len(bars) == len(table), f"Se espera una barra por año (hay {len(bars)})"
    assert np.allclose(
        [bar.get_x() + bar.get_width() / 2 for bar in bars], table["year"], rtol=0
    ), "Centre cada barra en el año que representa"
    assert np.allclose([bar.get_height() for bar in bars], table["thermal"]), (
        "Use la columna thermal (en GWh) como altura de las barras"
    )
    bottom, top = ax.get_ylim()
    assert (
        ax.get_yscale() == "linear"
        and bottom == 0
        and all(bar.get_y() == 0 for bar in bars)
        and top >= table["thermal"].max()
    ), "Muestre las barras completas desde cero en un eje lineal"


def check_units(fig: Figure) -> None:
    assert "GWh" in _axes(fig).get_ylabel(), "Incluya GWh en el rótulo del eje vertical"


def check_title(fig: Figure) -> None:
    assert any(title.strip() for title in _titles(fig)), "Escriba un título para la figura"


def check_source(fig: Figure) -> None:
    ax = _axes(fig)
    texts = [*_titles(fig), ax.get_xlabel(), ax.get_ylabel()]
    texts += [text.get_text() for text in [*ax.texts, *fig.texts] if text.get_visible()]
    assert any(re.search(r"\b(?:ICE|DOCSE)\b", text, re.IGNORECASE) for text in texts), (
        "Cite al ICE o a DOCSE en la figura"
    )


def check_figure(thermal_figure: Callable, cr) -> None:
    """Report the technical requirements for the figure returned by thermal_figure(cr)."""
    import matplotlib.pyplot as plt

    fig = thermal_figure(cr)
    try:
        items = [
            ("Barras anuales desde cero", lambda: check_bars(fig, cr)),
            ("Unidad del eje vertical", lambda: check_units(fig)),
            ("Título", lambda: check_title(fig)),
            ("Fuente", lambda: check_source(fig)),
        ]
        complete = 0
        for label, check in items:
            try:
                check()
            except AssertionError as error:
                print(f"[ ] {label}. {error}.")
            else:
                print(f"[x] {label}")
                complete += 1
        print(f"{complete} de {len(items)} requisitos técnicos")
    finally:
        if isinstance(fig, Figure):
            plt.close(fig)
