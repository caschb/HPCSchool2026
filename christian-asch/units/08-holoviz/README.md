# Scientific visualisation with HoloViz

Build figures a reader can take numbers from: units and colour scales, hvPlot/HoloViews views of observations and a numerical field, checked Datashader aggregates of millions of points, a Panel explorer, and exported figures that carry their provenance.

| | |
|---|---|
| Time | 90 min |
| Environment | `cpu` |
| Hardware | Any machine with 2 GB of free memory; on Kabré a Jupyter (Open OnDemand) session with 1-2 cores. Serving Panel from a compute node needs an SSH tunnel or a proxy (preflight). |
| Status | draft |
| Exit artifact | An exported monthly-temperature figure (PNG, SVG, interactive HTML) with an embedded provenance record, and a stand-alone HTML explorer |

## Outcomes

- Choose colour scales and limits that keep compared fields comparable, and diverging scales only for signed data
- Attach physical units to HoloViews dimensions so every axis, colour bar, and tooltip shows them
- Prepare aggregated data for a view and check it against an independent computation
- Aggregate millions of points with Datashader and verify the aggregate against np.histogram2d
- Explore data with a Panel app bound to analysis functions, with a static fallback
- Export a figure with the data identity, selection, units, and software needed to reproduce it

## Prerequisites

- Polars basics: filter, group_by, agg (bridge note at the top of the lesson)
- Matplotlib basics (imshow, plot, colour bars)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Plotting principles | 10 | core | `#plotting-principles` |
| hvPlot and HoloViews views | 20 | core | `#hvplot-views` |
| Datashader: aggregate, then draw | 30 | core | `#datashader` |
| Interactive exploration with Panel | 20 | core | `#panel-exploration` |
| Export a figure someone can reproduce | 10 | core | `#export-and-static` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| Monthly means per region, with units | minimum | `hvplot-views` | `exercises/views.py` | `solutions/views.py` |

Check your work with `uv run pytest units/08-holoviz --target exercises`; `uv run pytest units/08-holoviz` checks the reference answers.

## Data and reference results

- `supplied/analysis.py` (reference): Analysis functions shared by the lesson, the Panel explorer, and the exported figure (loading, daily summaries, units, static rendering, provenance)
- `supplied/explorer.py` (reference): Panel explorer: region and variable widgets bound to analysis.daily_view; also runs under `panel serve`
