# How a GPU executes work, and what it costs to get data there

Compare GPU and CPU on growing problems to see launch cost versus throughput, measure transfer and device-memory bandwidth, decide when offloading pays, and see how float64 rates differ between GPUs.

| | |
|---|---|
| Time | 25 min |
| Environment | `gpu` |
| Hardware | An NVIDIA GPU with the course gpu environment; on Kabré a Jupyter session on nukwa-l40s or nukwa-v100 (shared GPU) |
| Status | draft |
| Exit artifact | A break-even calculation for the heat model from measured CPU, GPU, and transfer times |

## Outcomes

- Describe host, device, kernels, threads, warps, and SMs, and why small problems do not benefit
- Measure transfer and device-memory bandwidth and explain their ratio
- Decide from measurements when moving a calculation to the GPU pays off end to end
- Explain why float32 and float64 rates differ by GPU and which kernels that matters for

## Prerequisites

- NumPy arrays
- Reading a timing with median and spread (bridge note at the top)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Many slow workers, launched from the CPU | 10 | core | `#execution-model` |
| Device memory and the cost of getting there | 10 | core | `#memory-and-transfers` |
| Precision is a hardware choice too | 5 | core | `#precision` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| Break-even steps for offloading | minimum | `memory-and-transfers` | `exercises/offload.py` | `solutions/offload.py` |

Check your work with `uv run pytest units/03-gpu-concepts --target exercises`; `uv run pytest units/03-gpu-concepts` checks the reference answers.
