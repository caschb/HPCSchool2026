from pathlib import Path

import pandas as pd
import pytest

from course_hpc import viz_checks
from course_hpc.units import load_module

UNIT = Path(__file__).parent.parent


@pytest.fixture
def cr():
    table = pd.read_csv(UNIT / "data" / "costa-rica-electricity.csv")
    table.columns = [name.removesuffix("_gwh") for name in table.columns]
    return table


@pytest.fixture
def figure(unit_target, cr):
    path = UNIT / unit_target / "figure.py"
    if not path.exists():
        pytest.skip(
            "this unit's exercise is written in a cell of lesson.ipynb, which checks it; "
            "the reference answer arrives in solutions/ after the session"
        )
    return load_module(path).thermal_figure(cr)


def test_operator_table_is_consistent(cr):
    sources = ["hydro", "geothermal", "wind", "bagasse", "solar", "thermal"]
    assert (cr[sources].sum(axis=1) - cr["production"]).abs().max() < 0.02
    assert (cr["production"] + cr["exchange"] - cr["demand"]).abs().max() < 0.02


def test_bars_show_the_thermal_column_from_zero(figure, cr):
    viz_checks.check_bars(figure, cr)


def test_the_figure_has_units_title_and_source(figure):
    viz_checks.check_units(figure)
    viz_checks.check_title(figure)
    viz_checks.check_source(figure)


@pytest.mark.parametrize("comparison_year", [2019, 2025])
def test_review_accepts_two_highlights_and_an_original_title(cr, comparison_year, capsys):
    import matplotlib.pyplot as plt

    def submission(table):
        fig, ax = plt.subplots()
        colors = [
            {2024: "tab:orange", comparison_year: "tab:blue"}.get(year, "0.7")
            for year in table["year"]
        ]
        ax.bar(table["year"], table["thermal"], color=colors)
        ax.set_ylabel("Generación térmica (GWh)")
        ax.set_title(f"Contraste con {comparison_year}")
        fig.text(0.02, 0.02, "Fuente: DOCSE")
        return fig

    viz_checks.check_figure(submission, cr)
    assert "4 de 4 requisitos técnicos" in capsys.readouterr().out
