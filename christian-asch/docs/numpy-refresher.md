# Repaso de NumPy (unos 30 minutos, antes del curso)

El curso supone que usted puede hacer lo siguiente. Ejecute cada bloque en el
kernel *Course (Python4HPC)* (o con `uv run python`) y prediga la salida
antes de mirarla.

## Arreglos, forma, dtype

```python
import numpy as np

a = np.arange(12, dtype=np.float64).reshape(3, 4)
print(a.shape, a.dtype, a.size, a.nbytes)  # (3, 4) float64 12 96
```

Todos los elementos tienen el mismo dtype. `float64` usa 8 bytes por valor;
`float32`, 4.

## Aritmética elemento a elemento y difusión (broadcasting)

```python
b = a * 2 + 1  # se aplica a cada elemento; sin ciclo de Python
row = np.array([1.0, 0.0, -1.0, 0.5])
print(a + row)  # la fila se difunde a cada fila de a
print(a.sum(), a.sum(axis=0), a.max(axis=1))
```

## Rebanadas y vistas

```python
print(a[1, 2])  # un elemento: fila 1, columna 2
print(a[:, 1])  # columna 1
print(a[1:, :-1])  # filas 1.., todas las columnas menos la última
v = a[:2, :2]
v[0, 0] = 100.0
print(a[0, 0])  # 100.0: una rebanada es una *vista* de la misma memoria
c = a[:2, :2].copy()  # una copia independiente
```

Las lecciones de difusión de calor usan rebanadas desplazadas: para una
malla `u`, `u[2:, 1:-1]` es "la vecina de abajo" de cada punto interior, y
`u[1:-1, :-2]` es "la vecina de la izquierda".

```python
u = np.arange(25.0).reshape(5, 5)
interior = u[1:-1, 1:-1]
below = u[2:, 1:-1]
print(interior.shape, below.shape)  # ambas (3, 3)
print(below - interior)  # 5.0 en todas partes: una fila más adelante
```

## Funciones útiles

```python
x = np.linspace(0.0, 1.0, 5)  # 5 puntos igualmente espaciados, con ambos extremos
X, Y = np.meshgrid(x, x, indexing="ij")
i = np.argmax(a)  # índice en el arreglo aplanado
print(np.unravel_index(i, a.shape))  # de vuelta a (fila, columna)
print(np.allclose(a, a + 1e-12))  # comparación con una tolerancia
```

## Compruebe lo que sabe

1. ¿Cuánto es `np.zeros((1000, 1000)).nbytes` en megabytes?
2. Escriba con rebanadas la suma de las cuatro vecinas de cada punto interior de `u`.
3. ¿Por qué modificar una rebanada a veces cambia el arreglo original?

Respuestas: 1. 8 MB. 2. `u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2]`.
3. Las rebanadas básicas son vistas de la misma memoria; use `.copy()` para
que sean independientes.
