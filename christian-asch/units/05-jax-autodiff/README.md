# Automatic differentiation and a parameter fit

Differentiate programs with jax.grad, compare with finite differences, understand the memory cost of reverse mode through a simulation, and fit a diffusion coefficient to a noisy observation with gradients through the solver.

| | |
|---|---|
| Time | 25 min |
| Environment | `jax` |
| Hardware | The course jax environment; GPU optional |
| Status | draft |
| Exit artifact | A differentiated numerical function checked against finite differences and a recovered diffusion coefficient |

## Outcomes

- Compute exact derivatives of numerical programs with jax.grad and check them against finite differences
- Explain why reverse-mode AD through a time loop costs memory proportional to the number of steps
- Fit a physical parameter by gradient descent through a simulation, keeping it in its valid range by reparametrisation

## Prerequisites

- JAX arrays and jit (bridge note; covered in jax-basics)

No file produced by another unit is needed: starting code, data, and reference results are in this folder.

## Sections

| Section | Min | Level | Anchor in `lesson.ipynb` |
|---|---:|---|---|
| Derivatives of programs | 10 | core | `#grad-basics` |
| Fit a diffusion coefficient to an observation | 15 | core | `#parameter-fit` |

## Exercises

| Exercise | Level | Section | Starting file | Reference answer |
|---|---|---|---|---|
| Loss and gradient-based fit of the diffusion number | minimum | `parameter-fit` | `exercises/fit.py` | `solutions/fit.py` |

Check your work with `uv run pytest units/05-jax-autodiff --target exercises`; `uv run pytest units/05-jax-autodiff` checks the reference answers.
