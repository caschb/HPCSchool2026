# Referencias

Documentación oficial y tutoriales usados para preparar las dos lecciones.
Revise las versiones: PyTorch, JAX y Flax cambian rápido (las lecciones se
probaron con PyTorch 2.15, JAX 0.12, Flax 0.12 y Optax 0.2).

## PyTorch

- Tutoriales oficiales: <https://pytorch.org/tutorials/>
- *Learn the Basics* (tensores, `Dataset`/`DataLoader`, autograd, optimización, guardar y cargar): <https://pytorch.org/tutorials/beginner/basics/intro.html>
- Semántica de CUDA (ejecución asíncrona, flujos): <https://pytorch.org/docs/stable/notes/cuda.html>
- Precisión mixta automática (`torch.autocast`): <https://pytorch.org/docs/stable/amp.html>
- `torch.compile`: <https://pytorch.org/docs/stable/torch.compiler.html>
- Perfilado (`torch.profiler`): <https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html>
- Guardar y cargar modelos (`state_dict`): <https://pytorch.org/tutorials/beginner/saving_loading_models.html>

## JAX y Flax

- JAX, *The Sharp Bits* (trazado, efectos de Python, formas): <https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html>
- JAX, ejecución asíncrona: <https://docs.jax.dev/en/latest/async_dispatch.html>
- Flax NNX, *Basics*: <https://flax.readthedocs.io/en/latest/nnx_basics.html>
- Flax NNX, tutorial de MNIST: <https://flax.readthedocs.io/en/latest/mnist_tutorial.html>
- Flax, *Why Flax NNX?* y migración desde Linen: <https://flax.readthedocs.io/en/latest/why.html>, <https://flax.readthedocs.io/en/latest/migrating/linen_to_nnx.html>
- Flax, *From PyTorch to JAX and Flax*: <https://flax.readthedocs.io/en/latest/migrating/pytorch_to_jax_flax.html>
- Optax: <https://optax.readthedocs.io/>

## Los cuadernos de UvA

- Phillip Lippe, *Introduction to PyTorch* y *Introduction to JAX+Flax* (UvA Deep Learning Course, MIT): <https://uvadlc-notebooks.readthedocs.io/en/latest/>. Usan la API *Linen* de Flax; estas lecciones usan NNX.

## Medir bien

- La metodología de las lecciones (primera llamada aparte, mediana y dispersión, frontera de la medición, validar antes de comparar) está en `src/course_dl/measure.py`.

Las páginas de Flax aparecían en el buscador al preparar el material. Las
direcciones de PyTorch y JAX se escribieron de la documentación conocida y
no se abrieron desde el entorno de preparación: si una ya no abre, busque el
título en el sitio.
