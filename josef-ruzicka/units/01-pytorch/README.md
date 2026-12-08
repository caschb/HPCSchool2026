# PyTorch: de los tensores a un clasificador de dígitos

Entrenar con PyTorch una red neuronal que reconoce dígitos escritos a mano
(MNIST), entendiendo cada pieza: tensores, autograd, el modelo, el ciclo de
entrenamiento y cómo medir bien su tiempo en la GPU.

| | |
|---|---|
| Cuaderno | `lesson.ipynb` (en Colab: `colab/01-pytorch.ipynb`) |
| Tiempo | 45 min |
| Hardware | una GPU NVIDIA si hay (en Kabré, `nukwa-l40s` o `nukwa-v100`); también corre en la CPU |
| Producto final | un clasificador con cerca de 97 % de exactitud y una medición (`results/pytorch.jsonl`) que la lección `02-flax` retoma |

## Requisitos previos

Python y NumPy. Nada de PyTorch ni de aprendizaje profundo: el cuaderno lo
explica todo desde el principio.

## Secciones

| Sección | Min | Qué se aprende |
|---|---:|---|
| 1. Los datos: MNIST | 4 | imágenes como filas de 784 números, entrenamiento y prueba |
| 2. Tensores | 5 | `torch.from_numpy`, `.to(device)`, forma y tipo |
| 3. Autograd | 8 | `requires_grad`, `loss.backward()`, descenso de gradiente a mano |
| 4. Un modelo: `nn.Module` | 7 | capas `nn.Linear`, ReLU, `forward`, parámetros |
| 5. El ciclo de entrenamiento | 10 | los cinco pasos, `DataLoader`, optimizador, exactitud |
| 6. Medir en la GPU | 8 | la GPU trabaja en diferido, sincronizar, mediana de una época, tamaño de lote |
| 7. Resumen | | |

## Ejercicios

Cada uno se completa reemplazando los `...` de las líneas `# TODO`; la celda
siguiente lo verifica («correcto», o «incompleto» con una pista).

| Ejercicio | Sección | Qué se completa |
|---|---|---|
| 1. Un lote en el dispositivo | 2 | tomar 5 imágenes, convertirlas en tensor, moverlas a `device` |
| 2. Descenso de gradiente a mano | 3 | `backward`, el paso de actualización, borrar el gradiente |
| 3. Una red con una capa oculta | 4 | la segunda capa y su uso en `forward` |
| 4. Una época de entrenamiento | 5 | `zero_grad`, `backward`, `step` |
| Para explorar (opcional) | 6 | medir otro factor: `bfloat16` o `torch.compile` |

Variable de entorno: `COURSE_DL_QUICK=1` usa menos datos y épocas para
comprobar rápido que todo corre.
