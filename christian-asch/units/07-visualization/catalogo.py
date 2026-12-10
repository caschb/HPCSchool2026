"""Genera catalogo.ipynb y catalogo.pdf con los CSV locales de la unidad."""

import base64
import inspect
import io
import json
from pathlib import Path
from textwrap import dedent, fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

UNIT = Path(__file__).resolve().parent
BLUE = "#26617a"
RUST = "#9a4424"
INK = "#202c32"
GRAY = "#b9c3c7"


def page(title, subtitle):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.055, 0.93, title, size=24, weight="bold", color=INK)
    fig.text(0.056, 0.886, subtitle, size=12, color=INK)
    return fig


def example(fig, position, title, question, reading):
    top = 0.824 - 0.274 * position
    fig.text(0.055, top, title, size=15, color=BLUE, weight="bold")
    fig.text(0.055, top - 0.035, question, size=10, weight="bold")
    fig.text(
        0.055,
        top - 0.055,
        fill(reading, width=62),
        size=10.5,
        linespacing=1.32,
        va="top",
        color=INK,
    )
    ax = fig.add_axes((0.617, top - 0.142, 0.325, 0.17))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def save(pdf, fig, source):
    fig.text(0.055, 0.018, source, size=8, color="0.32")
    pdf.savefig(fig)
    plt.close(fig)


def load_data(data):
    cr = pd.read_csv(data / "costa-rica-electricity.csv").set_index("year")
    renewable = cr.production_gwh - cr.thermal_gwh
    balance = renewable - cr.demand_gwh
    fuels = ["thermal_gwh", "geothermal_gwh", "wind_gwh"]
    world = pd.read_csv(data / "world-electricity.csv")
    intensity = "carbon_intensity_gco2_per_kwh"
    sample = world[world.year == 2022].dropna(subset=["population", "gdp", intensity])
    return cr, renewable, balance, fuels, sample, intensity


def simulated_runs():
    rng = np.random.default_rng(42)
    hilos = np.repeat([1, 2, 4, 8], 240)
    espera_ms = rng.gamma(shape=2, scale=90, size=len(hilos))
    segundos = 3 / hilos + 0.2 + espera_ms / 1000 + rng.normal(0, 0.04, len(hilos))
    return pd.DataFrame({"hilos": hilos, "espera_ms": espera_ms, "segundos": segundos})


def temperature_field():
    x = np.linspace(-2, 2, 51)
    y = np.linspace(-1.5, 1.5, 41)
    xx, yy = np.meshgrid(x, y)
    temperature = 20 + 16 * np.exp(-((xx - 0.4) ** 2 + 2 * yy**2))
    return x, y, temperature


def lineas(ax, cr, renewable):
    ax.plot(cr.index, cr.demand_gwh, color=INK, label="Demanda")
    ax.plot(cr.index, renewable, color=BLUE, linestyle="--", label="Renovable")
    ax.set(ylabel="GWh", xticks=[2015, 2019, 2024])
    ax.legend(frameon=False, fontsize=8)


def saldo_anual(ax, cr, balance):
    ax.bar(cr.index, balance, color=np.where(balance >= 0, BLUE, RUST))
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set(ylabel="Saldo (GWh)", xticks=[2015, 2019, 2021, 2024])


def barras_horizontales(ax, cr, fuels):
    values = (
        cr.loc[2025, fuels]
        .rename(index=dict(zip(fuels, ["Térmica", "Geotérmica", "Eólica"], strict=True)))
        .sort_values()
    )
    ax.barh(values.index, values, color=BLUE)
    ax.set_xlabel("Generación (GWh)")


def pendientes(ax, cr, fuels):
    for fuel, label, color in zip(
        fuels, ["Térmica", "Geotérmica", "Eólica"], [RUST, INK, BLUE], strict=True
    ):
        values = cr.loc[[2022, 2024], fuel]
        ax.plot(values.index, values, "o-", color=color)
        ax.text(2024.09, values.iloc[-1], label, va="center", size=8)
    ax.set(ylabel="GWh", xticks=[2022, 2024], xlim=(2021.85, 2025.0))


def cascada(ax, cr, renewable):
    row = cr.loc[2024]
    heights = [renewable.loc[2024], row.thermal_gwh, row.exchange_gwh, row.demand_gwh]
    bars = ax.bar(
        ["Renovable", "Térmica", "Imp. neta", "Demanda"],
        heights,
        bottom=[0, heights[0], sum(heights[:2]), 0],
        color=[BLUE, RUST, GRAY, INK],
    )
    ax.bar_label(bars, labels=[f"{x:,.0f}".replace(",", " ") for x in heights], size=8, padding=2)
    ax.set(ylabel="GWh", ylim=(0, 15500))


def mapa_calor(ax, cr, fuels):
    amounts = cr[fuels].T
    ax.imshow(amounts.div(amounts.max(axis=1), axis=0), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set(
        yticks=range(3),
        yticklabels=["Térmica", "Geotérmica", "Eólica"],
        xticks=[0, 4, 8, 10],
        xticklabels=cr.index[[0, 4, 8, 10]],
    )


def dispersion(ax, sample, intensity):
    ax.scatter(sample.gdp / sample.population, sample[intensity], s=8, color=BLUE, alpha=0.65)
    ax.set(
        xscale="log",
        xlabel="PIB por persona (dólares internacionales, escala log)",
        ylabel="g CO₂/kWh",
    )


def histograma(ax, sample, intensity):
    bins = np.arange(0, sample[intensity].max() + 100, 100)
    sns.histplot(data=sample, x=intensity, bins=bins, color=BLUE, ax=ax)
    ax.set(xlabel="Intensidad de carbono (g CO₂/kWh)", ylabel="Países")


def barras_porcentuales(ax, cr):
    years = [2019, 2024, 2025]
    thermal = 100 * cr.loc[years, "thermal_gwh"] / cr.loc[years, "production_gwh"]
    ax.barh(range(3), thermal, color=RUST, label="Térmica")
    ax.barh(range(3), 100 - thermal, left=thermal, color=GRAY, label="Renovable")
    ax.set(yticks=range(3), yticklabels=years, xlim=(0, 100), xlabel="Producción nacional (%)")
    ax.legend(loc="lower right", frameon=True, fontsize=8)


def area_apilada(ax, cr, renewable):
    ax.stackplot(
        cr.index, renewable, cr.thermal_gwh, colors=[BLUE, RUST], labels=["Renovable", "Térmica"]
    )
    ax.set(ylabel="Generación (GWh)", xticks=[2015, 2019, 2024], ylim=(0, None))
    ax.legend(loc="lower left", fontsize=8)


def cajas(ax, runs):
    counts = sorted(runs["hilos"].unique())
    samples = [runs.loc[runs.hilos == count, "segundos"] for count in counts]
    ax.boxplot(samples, positions=range(len(counts)), widths=0.55)
    ax.set(xticks=range(len(counts)), xticklabels=counts, xlabel="Hilos", ylabel="Tiempo (s)")


def acumulada(ax, sample, intensity):
    sns.ecdfplot(data=sample, x=intensity, stat="percent", color=BLUE, ax=ax)
    ax.set(xlabel="Intensidad (g CO₂/kWh)", ylabel="Países (%)", ylim=(0, 104))


def intervalos(ax, runs):
    quantiles = runs.groupby("hilos")["segundos"].quantile([0.1, 0.5, 0.9]).unstack()
    median = quantiles[0.5]
    ax.errorbar(
        quantiles.index,
        median,
        yerr=[median - quantiles[0.1], quantiles[0.9] - median],
        fmt="o",
        color=BLUE,
        capsize=4,
    )
    ax.set(xticks=quantiles.index, xlabel="Hilos", ylabel="Tiempo (s)")


def hexagonos(ax, runs):
    eight = runs[runs.hilos == 8]
    counts = ax.hexbin(eight.espera_ms, eight.segundos, gridsize=16, mincnt=1, cmap="Blues")
    ax.figure.colorbar(counts, ax=ax, label="Ejecuciones", pad=0.02)
    ax.set(xlabel="Espera (ms)", ylabel="Tiempo (s)")


def contornos(ax, x, y, temperature):
    lines = ax.contour(x, y, temperature, levels=[22, 25, 28, 31, 34], colors=BLUE)
    ax.clabel(lines, fmt="%d", fontsize=8)
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")


def vectores(ax, x, y, temperature):
    dy, dx = np.gradient(temperature, y, x)
    step = 5
    ax.quiver(
        x[::step],
        y[::step],
        -dx[::step, ::step],
        -dy[::step, ::step],
        angles="xy",
        scale_units="xy",
        scale=65,
        color=BLUE,
    )
    ax.set(xlabel="x (m)", ylabel="y (m)", aspect="equal")


def violin(ax, runs):
    sns.violinplot(
        data=runs,
        x="hilos",
        y="segundos",
        inner="quart",
        cut=0,
        density_norm="width",
        color=BLUE,
        ax=ax,
    )
    ax.set(xlabel="Hilos", ylabel="Tiempo (s)")


def crestas(ax, runs):
    from scipy.stats import gaussian_kde

    groups = sorted(runs.hilos.unique(), reverse=True)
    for baseline, threads in enumerate(groups):
        times = runs.loc[runs.hilos == threads, "segundos"]
        grid = np.linspace(times.min(), times.max(), 250)
        density = gaussian_kde(times)(grid)
        height = 0.95 * density / density.max()
        ax.axhline(baseline, color=GRAY, linewidth=0.6)
        ax.fill_between(grid, baseline, baseline + height, color=BLUE, alpha=0.8)
        median = times.median()
        ax.vlines(
            median,
            baseline,
            baseline + np.interp(median, grid, height),
            color="white",
            linewidth=1.5,
        )
    ax.set(
        yticks=range(len(groups)),
        yticklabels=groups,
        ylabel="Hilos",
        xlabel="Tiempo (s)",
        ylim=(-0.1, len(groups)),
    )


def raincloud(ax, runs):
    from scipy.stats import gaussian_kde

    # Las tres capas usan las mismas observaciones; el jitter solo separa puntos.
    rng = np.random.default_rng(17)
    groups = sorted(runs.hilos.unique(), reverse=True)
    for baseline, threads in enumerate(groups):
        times = runs.loc[runs.hilos == threads, "segundos"]
        grid = np.linspace(times.min(), times.max(), 250)
        density = gaussian_kde(times)(grid)
        height = 0.42 * density / density.max()
        ax.fill_between(grid, baseline + 0.12, baseline + 0.12 + height,
                        color=BLUE, alpha=0.55)
        ax.boxplot(
            [times], positions=[baseline], widths=0.14, vert=False,
            manage_ticks=False, showfliers=False, patch_artist=True,
            boxprops={"facecolor": "white", "edgecolor": INK},
            medianprops={"color": RUST, "linewidth": 1.5},
            whiskerprops={"color": INK}, capprops={"color": INK},
        )
        ax.scatter(times, baseline + rng.uniform(-0.32, -0.16, len(times)),
                   s=3, alpha=0.35, color=BLUE, linewidths=0)
    ax.set(yticks=range(len(groups)), yticklabels=groups, ylabel="Hilos",
           xlabel="Tiempo (s)", ylim=(-0.5, len(groups) - 0.35))


def volcan(ax):
    from scipy.stats import false_discovery_control, ttest_ind

    # 100 tareas y 12 ejecuciones independientes por versión de cada tarea.
    rng = np.random.default_rng(17)
    baseline = rng.normal(1, 0.18, size=(100, 12))
    shift = np.repeat([-0.45, 0.0, 0.45], [15, 70, 15])
    revised = rng.normal(1 + shift[:, None], 0.18, size=baseline.shape)
    # Tiempos en log2(segundos). La diferencia equivale al log2 del cociente
    # de medias geométricas (versión revisada / versión inicial).
    effect = revised.mean(axis=1) - baseline.mean(axis=1)
    p = ttest_ind(revised, baseline, axis=1, equal_var=False).pvalue
    adjusted = false_discovery_control(p, method="bh")
    selected = (abs(effect) >= 0.3) & (adjusted <= 0.05)
    sns.scatterplot(
        x=effect,
        y=-np.log10(adjusted),
        hue=selected,
        palette={False: GRAY, True: RUST},
        legend=False,
        s=18,
        ax=ax,
    )
    ax.axhline(-np.log10(0.05), color=INK, linewidth=0.7, linestyle=":")
    for limit in [-0.3, 0.3]:
        ax.axvline(limit, color=INK, linewidth=0.7, linestyle=":")
    ax.set(xlabel="Cambio de tiempo (log₂ revisada/inicial)", ylabel="-log₁₀(p ajustado)")


def sankey(ax, cr):
    from matplotlib.sankey import Sankey

    row = cr.loc[2024]
    thermal, imports = row.thermal_gwh, row.exchange_gwh
    gap = thermal + imports
    diagram = Sankey(ax=ax, scale=1 / gap, unit=None, gap=0.18)
    diagram.add(
        flows=[thermal, imports, -gap],
        orientations=[0, 1, 0],
        labels=["Térmica", "Imp. neta", "Brecha"],
        pathlengths=[0.5, 0.45, 0.5],
        facecolor=BLUE,
        alpha=0.8,
    )
    node = diagram.finish()[0]
    for label, value in zip(node.texts, [thermal, imports, gap], strict=True):
        label.set_text(f"{label.get_text()}\n{value:,.0f} GWh".replace(",", " "))
        label.set_fontsize(8)
    node.texts[0].set_ha("right")
    node.texts[1].set_va("bottom")
    node.texts[2].set_ha("left")
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def aluvial(ax):
    # Cada fila describe una trayectoria completa de la misma cohorte.
    stages = ["1 hilo", "2 hilos", "4 hilos"]
    paths = pd.DataFrame(
        [
            ("Lenta", "Lenta", "Lenta", 8),
            ("Lenta", "Lenta", "Rápida", 12),
            ("Lenta", "Rápida", "Rápida", 24),
            ("Rápida", "Rápida", "Rápida", 16),
        ],
        columns=[*stages, "tareas"],
    )
    width = paths["tareas"].to_numpy()
    # Apilar las trayectorias dentro de su categoría en cada eje.
    bottom = np.zeros((len(paths), len(stages)))
    for col, stage in enumerate(stages):
        start = 0
        for category in ["Lenta", "Rápida"]:
            members = paths[stage] == category
            counts = width[members]
            bottom[members, col] = start + np.cumsum(counts) - counts
            ax.vlines(col, start, start + counts.sum(), linewidth=5, color=INK)
            if col in (0, 2):
                side = -0.08 if col == 0 else 2.08
                ax.text(
                    side,
                    start + counts.sum() / 2,
                    f"{category}\n{counts.sum()}",
                    ha="right" if col == 0 else "left",
                    va="center",
                    fontsize=8,
                )
            start += counts.sum() + 5
    t = np.linspace(0, 1, 60)
    smooth = t * t * (3 - 2 * t)
    for row, count in enumerate(width):
        for col in range(len(stages) - 1):
            lo = bottom[row, col] + smooth * (bottom[row, col + 1] - bottom[row, col])
            ax.fill_between(
                col + t,
                lo,
                lo + count,
                color=[GRAY, RUST, BLUE, INK][row],
                alpha=0.8,
                edgecolor="white",
                linewidth=0.5,
            )
    ax.set(xticks=range(3), xticklabels=stages, yticks=[], xlim=(-0.42, 2.42))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


PAGES = [
    (
        "Seguir el cambio anual",
        "Lea niveles, cambios de orden y diferencias respecto de cero.",
        "ICE, DOCSE · Informe Anual 2025, tabla 5. Costa Rica, energía anual.",
        [
            (
                "Líneas",
                "¿Cuándo se separaron la demanda y la generación renovable?",
                "Busque 2024 y suba en vertical hasta cortar las dos líneas. La distancia entre ellas "
                "equivale a 1 555 GWh de demanda por encima de la generación renovable. Repita la lectura "
                "en 2019: apenas las separan 117 GWh. Cada vértice resume un año completo; para saber "
                "cuándo ocurrió el déficit dentro del año harían falta mediciones más frecuentes.",
                lineas,
            ),
            (
                "Gráfico de pendientes",
                "¿Cambió el orden de las tres fuentes de 2022 a 2024?",
                "Cada extremo sitúa una fuente en la escala de GWh de ese año. Siga la térmica desde 2022 "
                "hasta 2024: sube de 92 a 1 331 GWh y termina por encima de la eólica. El cruce indica que "
                "se invirtió su orden. Para fechar el cambio o saber si el crecimiento fue gradual, "
                "consulte las mediciones intermedias.",
                pendientes,
            ),
            (
                "Barras a ambos lados de cero",
                "¿En qué año hubo mayor excedente renovable?",
                "Parta de la línea de cero. Las barras que suben indican que la generación renovable "
                "superó la demanda anual; las que bajan muestran cuánto faltó. En 2021 sobraron unos 1 015 "
                "GWh y en 2024 faltaron 1 555 GWh. Si quiere determinar cuál de las dos cantidades cambió, "
                "vuelva a las líneas de demanda y generación.",
                saldo_anual,
            ),
        ],
    ),
    (
        "Comparar fuentes de electricidad",
        "Use los GWh para comparar magnitudes y los porcentajes para comparar composición.",
        "ICE, DOCSE · Informe Anual 2025, tabla 5. Costa Rica, energía anual.",
        [
            (
                "Barras horizontales",
                "¿Cuál de las tres fuentes generó más electricidad en 2025?",
                "Lea los nombres a la izquierda y compare los extremos derechos sobre la escala común en "
                "GWh. En 2025 la eólica llegó a 1 550 GWh y la geotérmica a 1 430 GWh: la separación entre "
                "sus extremos representa unos 120 GWh. La clasificación abarca las tres fuentes dibujadas; "
                "para ordenar todas las fuentes habría que incluir la hidroeléctrica.",
                barras_horizontales,
            ),
            (
                "Barras apiladas al 100 %",
                "¿Qué fracción de la producción nacional fue térmica?",
                "Cada barra suma el 100 % de la producción nacional de un año. Lea el extremo del tramo "
                "térmico: pasa de menos del 1 % en 2019 a cerca del 11 % en 2024. El resto corresponde a "
                "generación renovable. Para pasar del porcentaje a GWh necesita la producción total de ese "
                "mismo año; las importaciones quedan fuera de ese denominador.",
                barras_porcentuales,
            ),
            (
                "Áreas apiladas",
                "¿Cómo varió el total generado y cuánto aportó la térmica?",
                "Fije un año y recorra las franjas de abajo hacia arriba. La altura azul da la generación "
                "renovable; el espesor de la franja superior da la térmica. En 2024 esa franja se ensancha "
                "y vuelve a estrecharse en 2025. El contorno superior representa la suma de ambas fuentes. "
                "Para leer solo la térmica, reste las alturas de sus dos bordes.",
                area_apilada,
            ),
        ],
    ),
    (
        "Reconstruir un total y seguir un flujo",
        "Identifique la unidad que se conserva en cada paso.",
        "ICE, DOCSE · Informe Anual 2025, tabla 5. Costa Rica, energía anual.   Aluvial · cohorte ilustrativa de 60 tareas.",
        [
            (
                "Cascada",
                "¿Cómo se cubrió la demanda de 2024?",
                "La primera barra parte de cero y muestra la generación renovable. La térmica empieza "
                "donde termina esa barra: su altura añade 1 331 GWh al acumulado. El siguiente escalón "
                "añade 224 GWh de importación neta. La barra final vuelve a partir de cero para mostrar "
                "los 12 791 GWh de demanda. Sumar esa última barra contaría el total dos veces.",
                cascada,
            ),
            (
                "Diagrama de Sankey",
                "¿Cuántos GWh de cada origen cubrieron la brecha de 2024?",
                "Empiece por las dos entradas. La rama ancha aporta 1 331 GWh de generación térmica; la "
                "estrecha, 224 GWh de importación neta. Ambas desembocan en la brecha de 1 555 GWh, de la "
                "que la térmica cubrió alrededor del 86 %. Lea el grosor perpendicularmente a cada rama. "
                "Las curvas y su longitud solo facilitan seguir el recorrido.",
                sankey,
            ),
            (
                "Diagrama aluvial",
                "¿Qué tareas pasaron a tardar un segundo o menos?",
                "Cada columna clasifica las mismas 60 tareas según terminen en un segundo o menos. Siga la "
                "banda azul: sus 24 tareas empiezan lentas con un hilo, pasan a rápidas con dos y siguen "
                "rápidas con cuatro. El ancho se conserva durante el recorrido. Con cuatro hilos hay 52 "
                "rápidas en total; algunas ya eran rápidas desde el primer ensayo.",
                aluvial,
            ),
        ],
    ),
    (
        "Leer una distribución",
        "Elija entre contar observaciones, acumular proporciones y resumir cuartiles.",
        "Our World in Data / Ember · 165 países con datos completos en 2022.   Tiempos simulados · 240 ejecuciones por configuración, semilla 42.",
        [
            (
                "Histograma",
                "¿Cuántos países tienen intensidades de carbono parecidas?",
                "Elija un intervalo horizontal y lea la altura de su barra en el eje de países. Entre 500 "
                "y menos de 600 g CO₂/kWh hay 24 países de la muestra de 2022. Cada país contribuye una "
                "vez, independientemente de su población. Si amplía los intervalos, se sumarán los "
                "recuentos y algunos picos cercanos podrán quedar en la misma barra.",
                histograma,
            ),
            (
                "Distribución acumulada empírica",
                "¿Qué proporción de países quedó bajo un umbral dado?",
                "Busque 400 g CO₂/kWh en el eje horizontal, suba hasta la escalera y lea el porcentaje a "
                "la izquierda. En esta muestra, 73 de 165 países (44 %) están en ese umbral o por debajo. "
                "También puede empezar en el 50 % y avanzar hasta la curva para leer la mediana, unos 438 "
                "g CO₂/kWh. Todos los países pesan lo mismo.",
                acumulada,
            ),
            (
                "Diagramas de caja",
                "¿Cómo varían los tiempos entre ejecuciones de un problema?",
                "Cada caja resume 240 ejecuciones simuladas. Con ocho hilos, la raya central está cerca de "
                "0,73 s y la mitad central de los tiempos queda entre 0,66 y 0,80 s. Los bigotes llegan "
                "hasta los valores observados a menos de 1,5 rangos intercuartílicos de la caja. Los "
                "círculos muestran observaciones más alejadas que merece la pena examinar.",
                cajas,
            ),
        ],
    ),
    (
        "Comparar distribuciones entre grupos",
        "Compare la forma y la posición de los tiempos con violines y crestas.",
        "Tiempos simulados · 240 ejecuciones por configuración, semilla 42.",
        [
            (
                "Violín",
                "¿Dónde se concentran los tiempos para cada cantidad de hilos?",
                "Elija un número de hilos y lea los segundos en el eje vertical. A una altura dada, un "
                "violín ancho indica mayor concentración de ejecuciones cerca de ese tiempo. De los tres "
                "trazos interiores, el central marca la mediana; con ocho hilos está cerca de 0,73 s. "
                "Todos los violines tienen el mismo ancho máximo. Para comparar la posición de los picos "
                "en un eje horizontal común, use las crestas.",
                violin,
            ),
            (
                "Gráfico de crestas (ridgeplot)",
                "¿Hacia qué tiempos se desplaza el pico al añadir hilos?",
                "Cada fila contiene las mismas 240 ejecuciones que su violín. Lea los segundos de "
                "izquierda a derecha y mida la altura desde la base de esa fila. El pico sitúa los tiempos "
                "más frecuentes; la raya blanca marca la mediana. Con un hilo la mediana ronda 3,36 s; con "
                "ocho, 0,73 s. Los máximos se igualaron por grupo. Compare posiciones y colas; el "
                "suavizado influye en los picos visibles.",
                crestas,
            ),
        ],
    ),
    (
        "Combinar observaciones y resúmenes",
        "Lea las ejecuciones individuales junto a la densidad, los cuartiles o los percentiles.",
        "Tiempos simulados · 240 ejecuciones por configuración, semilla 42.   Raincloud · Allen et al. (2019), doi:10.12688/wellcomeopenres.15191.1.",
        [
            (
                "Nube de lluvia (raincloud plot)",
                "¿Qué observaciones hay detrás de la forma y del resumen?",
                "Cada fila muestra 240 ejecuciones: la media silueta azul representa su densidad "
                "suavizada; la caja, la mitad central; y la raya, la mediana (0,73 s con ocho hilos). "
                "Los bigotes usan 1,5 rangos intercuartílicos. Cada punto es una ejecución, incluidas "
                "las que quedan fuera de los bigotes. Su separación vertical solo evita superposiciones. "
                "Las densidades tienen el mismo alto máximo; el suavizado cambia su forma.",
                raincloud,
            ),
            (
                "Puntos con intervalos",
                "¿Cuál es el tiempo típico y cuánto difieren las repeticiones?",
                "Localice los ocho hilos. El punto sitúa la mediana en 0,73 s y la barra abarca "
                "aproximadamente de 0,60 a 0,92 s. Esos extremos son los percentiles 10 y 90 de las "
                "ejecuciones individuales. Compare los puntos para estudiar el tiempo típico y los "
                "extremos para estudiar la variación. Estimar la incertidumbre de la mediana requeriría "
                "otro intervalo.",
                intervalos,
            ),
        ],
    ),
    (
        "Comparar pares de mediciones",
        "Cada punto o celda responde a una pregunta sobre dos cantidades.",
        "Our World in Data / Ember · 165 países con datos completos en 2022.   Hexágonos y volcán · tiempos simulados.",
        [
            (
                "Dispersión",
                "¿Cómo varía la intensidad de carbono entre países de ingreso similar?",
                "Cada punto sitúa un país según su PIB por persona y la intensidad de carbono de su "
                "electricidad. Compare países en una franja vertical estrecha: con ingresos parecidos "
                "pueden tener intensidades muy distintas. En el eje horizontal, pasar de mil a diez mil "
                "ocupa la misma distancia que pasar de diez mil a cien mil. La nube describe una "
                "asociación observada en 2022.",
                dispersion,
            ),
            (
                "Densidad en hexágonos",
                "¿Dónde se concentran las ejecuciones con ocho hilos?",
                "Cada hexágono reúne ejecuciones con esperas y tiempos totales similares. Lea primero su "
                "posición en milisegundos y segundos; después use la escala de color para contar las "
                "ejecuciones de esa zona. La franja oscura de abajo a la izquierda concentra esperas "
                "cortas y tiempos bajos. Al aumentar el tamaño de las celdas también puede aumentar el "
                "recuento por celda.",
                hexagonos,
            ),
            (
                "Gráfico de volcán",
                "¿Qué tareas cambiaron de tiempo entre versiones?",
                "Cada punto compara dos versiones de una tarea simulada. A la izquierda de cero, la "
                "versión revisada tarda menos; a la derecha tarda más. Cuanto más alto está el punto, "
                "menor es su valor p ajustado por Benjamini-Hochberg. Los puntos coloreados superan ambos "
                "umbrales: magnitud de al menos 0,3 en escala log₂ y valor p ajustado de 0,05 o menos.",
                volcan,
            ),
        ],
    ),
    (
        "Leer matrices y campos",
        "Observe cómo el color, las curvas y las flechas representan cantidades distintas.",
        "ICE, DOCSE · Informe Anual 2025, tabla 5. Costa Rica, energía anual.   Campo térmico sintético, temperatura en °C y distancias en m.",
        [
            (
                "Mapa de calor",
                "¿En qué años alcanzó cada fuente su máximo?",
                "Elija una fila y recórrala de izquierda a derecha. Cada celda expresa la generación de "
                "ese año como fracción del máximo de la propia fuente. En la fila térmica, 2024 tiene el "
                "tono más oscuro. Dos celdas igual de oscuras en filas distintas pueden representar "
                "cantidades muy diferentes en GWh porque cada fila tiene su propio denominador.",
                mapa_calor,
            ),
            (
                "Curvas de nivel",
                "¿Dónde toma el campo el mismo valor?",
                "Siga la curva rotulada 28: la temperatura vale 28 °C en todo ese recorrido. Al avanzar "
                "hacia el centro cruza las curvas de 31 y 34 °C, de modo que la temperatura aumenta. Para "
                "comparar la rapidez del cambio, elija dos curvas consecutivas con el mismo salto de "
                "temperatura y mida la separación espacial más corta entre ellas.",
                contornos,
            ),
            (
                "Campo de flechas",
                "¿En qué dirección disminuye la temperatura?",
                "Sitúe el origen de una flecha en sus coordenadas y siga la punta. Indica la dirección de "
                "descenso más pronunciado de la temperatura en ese punto. Las flechas apuntan hacia fuera "
                "de la región caliente. Como comparten escala, una flecha más larga señala un mayor "
                "descenso por metro. La figura representa un gradiente espacial; para seguir una partícula "
                "necesitaría un campo de velocidades.",
                vectores,
            ),
        ],
    ),
]


RECIPE = """import matplotlib.pyplot as plt
import pandas as pd

raw = pd.read_csv("data/costa-rica-electricity.csv")
saldo = raw.production_gwh - raw.thermal_gwh - raw.demand_gwh
i = saldo.idxmax()

fig, ax = plt.subplots(layout="constrained")
ax.bar(raw.year, saldo, color="#b9c3c7")
ax.bar(raw.year[i], saldo[i], color="#26617a")
ax.axhline(0, color="0.2", linewidth=0.8)
ax.annotate(f"{saldo[i]:.0f} GWh", (raw.year[i], saldo[i]),
            xytext=(0, 5), textcoords="offset points",
            ha="center")
ax.margins(y=0.15)
ax.set(xlabel="Año", ylabel="Saldo renovable (GWh)",
       title="El mayor excedente anual se registró en 2021")
ax.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Fuente: ICE, DOCSE, Informe Anual 2025.",
              fontsize=8)
fig.savefig("saldo.pdf")
plt.show()"""


COMMANDS = [
    ("Evolución", "ax.plot(x, y)"),
    ("Categorías", "ax.barh(nombres, valores)"),
    ("Distribución", "sns.histplot(data=df, x=col, ax=ax)"),
    ("Asociación", "sns.scatterplot(data=df, x=a, y=b, ax=ax)"),
    ("Matriz", "ax.imshow(matriz, aspect='auto')"),
    ("Intervalos", "ax.errorbar(x, y, yerr=errores)"),
    ("Curvas de nivel", "ax.contour(x, y, campo)"),
    ("Vectores", "ax.quiver(x, y, u, v)"),
]


def cheatsheet(pdf):
    fig = page(
        "Guía rápida de Matplotlib y Seaborn", "Ejemplo reproducible desde la carpeta de la unidad."
    )
    fig.text(0.055, 0.81, "Una figura desde el CSV", color=BLUE, size=15, weight="bold")
    fig.text(0.055, 0.766, RECIPE, family="monospace", size=9.8, va="top", linespacing=1.45)
    fig.text(0.61, 0.81, "Elegir la marca", color=BLUE, size=15, weight="bold")
    for index, (label, command) in enumerate(COMMANDS):
        y = 0.762 - 0.055 * index
        fig.text(0.61, y, label, size=10, weight="bold")
        fig.text(0.61, y - 0.023, command, size=10, family="monospace")
    fig.text(0.61, 0.29, "Antes de compartir", color=BLUE, size=15, weight="bold")
    fig.text(
        0.61,
        0.24,
        "Lea el título sin mirar la figura. ¿Qué comparación\n"
        "promete? Localice el dato que la respalda.\n\n"
        "Compruebe unidad, período, escala y fuente.\n"
        "Para comunicar una sola cifra, escríbala en texto.\n"
        "Si el lector necesita valores exactos, use una tabla.",
        size=10,
        va="top",
        linespacing=1.55,
    )
    save(
        pdf,
        fig,
        "Selección de gráficos y atención visual · Cole Nussbaumer Knaflic, Storytelling with Data (2015).",
    )


def code_cell(identifier, source, count, outputs=None):
    return {
        "cell_type": "code",
        "id": identifier,
        "metadata": {},
        "execution_count": count,
        "outputs": outputs or [],
        "source": source.splitlines(keepends=True),
    }


def markdown(identifier, source):
    return {
        "cell_type": "markdown",
        "id": identifier,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def chart_output(fig):
    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=110)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"output_type": "display_data", "metadata": {}, "data": {"image/png": encoded}}


def generate():
    cr, renewable, balance, fuels, sample, intensity = load_data(UNIT / "data")
    runs = simulated_runs()
    x, y, temperature = temperature_field()
    variables = dict(
        cr=cr,
        renewable=renewable,
        balance=balance,
        fuels=fuels,
        sample=sample,
        intensity=intensity,
        runs=runs,
        x=x,
        y=y,
        temperature=temperature,
    )

    setup = """from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Abra el cuaderno desde la unidad o indique aquí la carpeta de los dos CSV.
data = Path("data")
if not (data / "world-electricity.csv").exists():
    for candidate in (Path("."), Path("units/07-visualization/data"),
                      Path("christian-asch/units/07-visualization/data"),
                      Path("/content/HPCSchool2026/christian-asch/units/07-visualization/data")):
        if (candidate / "world-electricity.csv").is_file():
            data = candidate
            break

"""
    setup += f"BLUE, RUST, INK, GRAY = {BLUE!r}, {RUST!r}, {INK!r}, {GRAY!r}\n\n"
    setup += "\n\n".join(
        inspect.getsource(fn).rstrip() for fn in (load_data, simulated_runs, temperature_field)
    )
    setup += """

cr, renewable, balance, fuels, sample, intensity = load_data(data)
runs = simulated_runs()
x, y, temperature = temperature_field()"""
    intro = """# Catálogo de visualización y guía rápida

Puede leer las figuras guardadas sin ejecutar el cuaderno. Para modificarlas, ejecute primero la celda de preparación y después el ejemplo que le interese. Necesita NumPy, pandas, SciPy, Matplotlib, Seaborn (0.13.2 o posterior) y los dos archivos de la carpeta `data/` de esta unidad. Si abre solo el cuaderno en Colab, suba `costa-rica-electricity.csv` y `world-electricity.csv` al panel *Archivos*.

Los balances anuales de Costa Rica proceden del ICE (DOCSE, *Informe Anual 2025*, tabla 5). Los gráficos de países usan los registros de 2022 con PIB, población e intensidad de carbono disponibles en la compilación de Our World in Data / Ember. Los tiempos de ejecución son simulados y la temperatura se calcula con una función conocida. El aluvial sigue una cohorte ilustrativa de 60 tareas. En las celdas con Seaborn, `sns` dibuja sobre los mismos ejes `ax` de Matplotlib.
"""
    index = "\n".join(
        f"- [{title}](#grupo-{i}) · " + ", ".join(item[0].lower() for item in charts)
        for i, (title, _, _, charts) in enumerate(PAGES, 1)
    )
    cells = [
        markdown(
            "inicio", intro + "\n" + index + "\n- [Guía rápida de Matplotlib y Seaborn](#guia)"
        ),
        code_cell("preparacion", setup, 1),
    ]
    count = 1
    with PdfPages(
        UNIT / "catalogo.pdf", metadata={"Title": "Catálogo de visualización y guía rápida"}
    ) as pdf:
        for i, (title, subtitle, source, charts) in enumerate(PAGES, 1):
            pdf_page = page(title, subtitle)
            cells.append(
                markdown(f"grupo-{i}", f'<a id="grupo-{i}"></a>\n## {title}\n\n{subtitle}')
            )
            for pos, (kind, question, reading, draw) in enumerate(charts):
                params = list(inspect.signature(draw).parameters)[1:]
                args = [variables[name] for name in params]
                ax = example(pdf_page, pos, kind, question, reading)
                draw(ax, *args)
                cells.append(
                    markdown(
                        draw.__name__, f"### {kind}\n\n{question}\n\n" + reading.replace("\n", " ")
                    )
                )
                code = 'fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")\n'
                code += 'ax.spines[["top", "right"]].set_visible(False)\n'
                code += dedent(inspect.getsource(draw).split("\n", 1)[1]).strip() + "\nplt.show()"
                preview, preview_ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
                preview_ax.spines[["top", "right"]].set_visible(False)
                draw(preview_ax, *args)
                count += 1
                cells.append(code_cell(f"ej-{draw.__name__}", code, count, [chart_output(preview)]))
                plt.close(preview)
            save(pdf, pdf_page, source)
        cheatsheet(pdf)
    cells.append(
        markdown(
            "guia",
            """<a id="guia"></a>
## Guía rápida de Matplotlib y Seaborn

| Pregunta | Llamada |
|---|---|
"""
            + "\n".join(f"| {label} | `{command}` |" for label, command in COMMANDS)
            + """

La siguiente celda guarda `saldo.pdf` en el directorio actual. Antes de compartirlo, lea el título y busque el dato que respalda la comparación. Compruebe la unidad, el período, la escala y la fuente. Para una sola cifra puede bastar una oración; una tabla facilita la consulta de valores exactos.""",
        )
    )
    cells.append(
        code_cell(
            "receta",
            RECIPE.replace(
                '"data/costa-rica-electricity.csv"', 'data / "costa-rica-electricity.csv"'
            ),
            None,
        )
    )
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (UNIT / "catalogo.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    with plt.rc_context({"font.size": 9, "axes.labelsize": 9, "pdf.fonttype": 42}):
        generate()
