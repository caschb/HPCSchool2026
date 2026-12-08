# Extra: una red convolucional

Cuaderno **opcional**, para quien termine antes las dos lecciones. Entrena
con PyTorch una red convolucional pequeña sobre MNIST, la compara con la red
de `01-pytorch` y muestra con una matriz de confusión qué dígitos confunde.

| | |
|---|---|
| Cuaderno | `lesson.ipynb` (en Colab: `colab/03-extra.ipynb`) |
| Tiempo | 20 a 30 min |
| Hardware | una GPU NVIDIA si hay; en la CPU cada época tarda más |
| Requisito | haber hecho `01-pytorch` (usa las mismas piezas) |

## Secciones y ejercicios

| Sección | Ejercicio | Qué se completa |
|---|---|---|
| 1. Por qué una convolución | | (un filtro de bordes hecho a mano) |
| 2. Imágenes como tensores de 4 dimensiones | 1 | `reshape` a (lote, 1, 28, 28) |
| 3. Una red convolucional pequeña | 2 | la segunda capa `nn.Conv2d` y su uso en `forward` |
| 4. Entrenarla y compararla | | (el ciclo ya está completo) |
| 5. La matriz de confusión | 3 | contar cada par (verdadero, predicho) |

Variable de entorno: `COURSE_DL_QUICK=1` usa menos datos y una época.
