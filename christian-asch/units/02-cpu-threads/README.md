# Threads, cores, and oversubscription

Relate cores, hardware threads, and the allocation's affinity mask to library thread pools; demonstrate oversubscription and the GIL; run a thread sweep that records its own correctness.

| | |
|---|---|
| Time | 45 min |
| Environment | `cpu` |
| Hardware | At least 4 CPUs; on Kabré a Jupyter session with 8 cores. Section 4 reference records come from an exclusive kura node |
| Status | draft |
| Exit artifact | A thread-sweep figure for a small and a large grid with a written explanation of where scaling stops |

## Outcomes

- Find the CPUs and physical cores an allocation provides and the thread counts libraries will use
- Explain and demonstrate oversubscription, including hardware-thread and nested-pool cases
- Distinguish Python threads under the GIL from compiled code that releases it
- Run a thread sweep that records correctness, and show a case where more threads are slower

## Prerequisites

- What a parallel loop is (bridge note at the top)
- Reading a timing with median and spread

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| What your allocation gives you, and what libraries assume | 10 | core | `#threads-and-cores` |
| Oversubscription | 10 | core | `#oversubscription` |
| Python threads and the GIL | 5 | core | `#gil` |
| A thread sweep with records | 20 | practice | `#thread-sweep` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| Size thread pools for several workers | minimum | `oversubscription` | `exercises/plan.py` | `solutions/plan.py` |
| Thread sweep returning checked records | practice | `thread-sweep` | `exercises/sweep.py` | `solutions/sweep.py` |

Check your work with `uv run pytest units/02-cpu-threads --target exercises`; `uv run pytest units/02-cpu-threads` checks the reference answers.

## Data and reference results

- `reference/heat-threads-kura.jsonl` (reference): Parallel heat step, n = 256, 1024, 4096, 1-20 threads, exclusive Kabré kura node
