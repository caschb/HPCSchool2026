# JAX: arrays, jit, and vmap

Use immutable JAX arrays, compile the heat model as one XLA loop with jit, time asynchronous work correctly, batch a parameter study with vmap, and validate a CPU/GPU comparison.

| | |
|---|---|
| Time | 50 min |
| Environment | `jax` |
| Hardware | The course jax environment; an NVIDIA GPU recommended (on Kabré nukwa-l40s or nukwa-v100, shared GPU); runs on a CPU too |
| Status | draft |
| Exit artifact | A jitted heat solver checked against the exact solution, and a validated CPU/GPU timing comparison |

## Outcomes

- Write array code with JAX's immutable arrays and functional updates
- Compile a time loop with jit and lax.fori_loop, and explain tracing, static arguments, and recompilation
- Batch a parameter study with vmap and explain when batching pays off
- Produce a validated, fairly timed CPU/GPU comparison

## Prerequisites

- NumPy arrays and slicing
- Asynchronous GPU work and fair timing (bridge note; covered in gpu-timing)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| JAX arrays and jit | 20 | core | `#jax-arrays-jit` |
| vmap: batches without writing loops | 20 | core | `#vmap` |
| A validated CPU/GPU comparison | 10 | core | `#cpu-gpu-comparison` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| One compiled loop with jit and fori_loop | minimum | `jax-arrays-jit` | `exercises/jax_heat.py` | `solutions/jax_heat.py` |
| A batch of diffusion coefficients with vmap | practice | `vmap` | `exercises/jax_heat.py` | `solutions/jax_heat.py` |

Check your work with `uv run pytest units/04-jax-basics --target exercises`; `uv run pytest units/04-jax-basics` checks the reference answers.
