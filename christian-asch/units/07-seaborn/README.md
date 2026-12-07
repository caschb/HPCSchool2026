# Statistical graphics with Seaborn

Draw distributions, estimates with error bands, and small multiples from a long-form table with Seaborn, and decide what the band of a line plot means: spread of readings, spread between stations, or uncertainty of a mean.

| | |
|---|---|
| Time | 30 min |
| Environment | `cpu` |
| Hardware | Any machine with 1 GB of free memory; on Kabré a Jupyter (Open OnDemand) session with 1-2 cores |
| Status | draft |
| Exit artifact | A daily-cycle figure per region whose band is the spread between stations, with units on its axes, checked against an independent computation |

## Outcomes

- Map the columns of a long-form table to x, y, hue, and facets with Seaborn's axes-level and figure-level functions
- Show a distribution instead of only its mean, and choose between box, violin, and ECDF views
- State what an error band shows (sd, percentile interval, or confidence interval) and which rows count as independent replicates
- Compare groups in small multiples with shared axes and export the figure

## Prerequisites

- Polars basics: filter, group_by, agg (bridge note at the top of the lesson)
- Matplotlib basics (figure, axes, labels)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Long-form tables and distributions | 10 | core | `#long-form-distributions` |
| Estimates and what their bands mean | 12 | core | `#estimates-and-intervals` |
| Small multiples with shared axes | 8 | core | `#facets` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| The daily cycle per region, with the spread between stations | minimum | `estimates-and-intervals` | `exercises/cycle.py` | `solutions/cycle.py` |

Check your work with `uv run pytest units/07-seaborn --target exercises`; `uv run pytest units/07-seaborn` checks the reference answers.
