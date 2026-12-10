"""Figura de referencia para el encargo sobre generación térmica."""

import matplotlib.pyplot as plt


def thermal_figure(cr):
    """Compara la generación térmica de 2024 y 2025 en la serie anual."""
    years = cr["year"]
    thermal = cr["thermal"]
    selected = years.isin([2024, 2025])
    colors = ["#a73419" if highlight else "0.75" for highlight in selected]

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    bars = ax.bar(years, thermal, color=colors)
    labels = [
        f"{value:,.0f}".replace(",", " ") if highlight else ""
        for value, highlight in zip(thermal, selected, strict=True)
    ]
    ax.bar_label(bars, labels=labels, padding=4)
    ax.set(
        title="La generación térmica cayó un 86 % entre 2024 y 2025",
        xticks=sorted(years),
        ylabel="Generación térmica anual (GWh)",
    )
    ax.margins(y=0.16)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Fuente: ICE, DOCSE, Informe Anual 2025, tabla 5.", fontsize=9)
    return fig
