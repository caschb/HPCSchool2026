# NumPy refresher (about 30 minutes, before the course)

The course assumes you can do the following. Run each block in the *Course
CPU* kernel (or `uv run python`) and predict the output before you look.

## Arrays, shape, dtype

```python
import numpy as np

a = np.arange(12, dtype=np.float64).reshape(3, 4)
print(a.shape, a.dtype, a.size, a.nbytes)  # (3, 4) float64 12 96
```

Every element has the same dtype. `float64` uses 8 bytes per value, `float32` 4.

## Element-wise arithmetic and broadcasting

```python
b = a * 2 + 1  # applies to every element; no Python loop
row = np.array([1.0, 0.0, -1.0, 0.5])
print(a + row)  # the row is broadcast to every row of a
print(a.sum(), a.sum(axis=0), a.max(axis=1))
```

## Slicing and views

```python
print(a[1, 2])  # one element: row 1, column 2
print(a[:, 1])  # column 1
print(a[1:, :-1])  # rows 1.., all columns but the last
v = a[:2, :2]
v[0, 0] = 100.0
print(a[0, 0])  # 100.0: a slice is a *view* of the same memory
c = a[:2, :2].copy()  # an independent copy
```

The heat-diffusion lessons use shifted slices: for a grid `u`,
`u[2:, 1:-1]` is "the neighbour below" of every interior point, and
`u[1:-1, :-2]` is "the neighbour to the left".

```python
u = np.arange(25.0).reshape(5, 5)
interior = u[1:-1, 1:-1]
below = u[2:, 1:-1]
print(interior.shape, below.shape)  # both (3, 3)
print(below - interior)  # 5.0 everywhere: one row further on
```

## Useful functions

```python
x = np.linspace(0.0, 1.0, 5)  # 5 evenly spaced points including both ends
X, Y = np.meshgrid(x, x, indexing="ij")
i = np.argmax(a)  # index into the flattened array
print(np.unravel_index(i, a.shape))  # back to (row, column)
print(np.allclose(a, a + 1e-12))  # comparison with a tolerance
```

## Check yourself

1. What is `np.zeros((1000, 1000)).nbytes` in megabytes?
2. Write the sum of the four neighbours of every interior point of `u` with slices.
3. Why does modifying a slice sometimes change the original array?

Answers: 1. 8 MB. 2. `u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]`.
3. Basic slices are views of the same memory; use `.copy()` for independence.
