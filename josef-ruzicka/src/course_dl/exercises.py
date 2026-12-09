"""Checks for the fill-in exercises of both lessons.

Each ``check_*`` function runs the learner's code on a small case and either
prints "Ejercicio N correcto: ...", or raises ``ExerciseNotDone`` with
a hint in Spanish that says what is missing. Errors raised by the learner's code
are caught and explained the same way, so a beginner never has to read a long
traceback from inside PyTorch or JAX.

PyTorch and JAX are imported inside the functions that need them.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np


class ExerciseNotDone(Exception):
    """The exercise is not complete yet; the message says what to look at."""


_done: set[int] = set()


def _fail(number: int, hint: str, error: BaseException | None = None) -> None:
    __tracebackhide__ = True  # IPython: show the message, not this function
    _done.discard(number)
    if error is not None and "ellipsis" in str(error).lower():
        hint, error = "todavía queda algún `...` sin reemplazar en las líneas TODO.", None
    detail = f"\n   (el error fue: {type(error).__name__}: {error})" if error is not None else ""
    raise ExerciseNotDone(f"Ejercicio {number} incompleto: {hint}{detail}") from None


def _ok(number: int, message: str) -> None:
    _done.add(number)
    print(f"Ejercicio {number} correcto: {message}")


def require(*numbers: int) -> None:
    """Stop a lesson cell, with a clear message, if it needs an exercise that is not done yet."""
    __tracebackhide__ = True
    missing = [n for n in numbers if n not in _done]
    if missing:
        if len(missing) == 1:
            what = f"el ejercicio {missing[0]}: complételo"
        else:
            which = ", ".join(str(n) for n in missing[:-1]) + f" y {missing[-1]}"
            what = f"los ejercicios {which}: complételos"
        raise ExerciseNotDone(f"Esta celda usa {what} y ejecute su verificación antes.") from None


# --- PyTorch -------------------------------------------------------------------------------------


def check_torch_to_device(fn, device) -> None:
    __tracebackhide__ = True
    import torch

    images = np.random.default_rng(0).random((8, 784), dtype=np.float32)
    try:
        out = fn(images)
    except Exception as error:
        _fail(1, "la función falló al ejecutarse; revise las dos líneas TODO.", error)
    if out is None or out is Ellipsis:
        _fail(1, "la función todavía devuelve `...`: complete las líneas TODO.")
    if not isinstance(out, torch.Tensor):
        _fail(1, f"debe devolver un tensor de PyTorch, no un {type(out).__name__}. "
                 "Use torch.from_numpy(images).")  # fmt: skip
    if out.shape != (5, 784):
        _fail(1, f"el tensor tiene forma {tuple(out.shape)} y debería ser (5, 784): "
                 "¿tomó solo las 5 primeras imágenes con images[:5]?")  # fmt: skip
    if out.device.type != torch.device(device).type:
        _fail(
            1, f"el tensor está en '{out.device}' y debería estar en '{device}': use .to(device)."
        )
    if not np.array_equal(out.cpu().numpy(), images[:5]):
        _fail(1, "los valores no coinciden con las 5 primeras imágenes.")
    _ok(1, f"un tensor de forma {tuple(out.shape)}, tipo {out.dtype}, en '{out.device}'.")


def check_torch_fit(fn) -> None:
    __tracebackhide__ = True
    try:
        w = fn()
    except Exception as error:
        _fail(2, "la función falló al ejecutarse; revise las líneas TODO.", error)
    if w is None or w is Ellipsis:
        _fail(2, "la función todavía devuelve `...`: complete las líneas TODO.")
    if getattr(w, "grad", None) is None:
        _fail(2, "w no tiene gradiente: ¿llamó a loss.backward()?")
    value = float(w.detach())
    if abs(value - 3.0) > 0.05:
        _fail(2, f"w terminó en {value:.3f} y debería acercarse a 3.0. Revise la actualización "
                 "(w -= lr * w.grad, dentro de torch.no_grad()) y que borra el gradiente "
                 "en cada paso (w.grad.zero_()).")  # fmt: skip
    _ok(2, f"el descenso de gradiente llevó w de 0 a {value:.3f} (el valor verdadero es 3).")


def check_torch_mlp(model_class) -> None:
    __tracebackhide__ = True
    import torch
    from torch import nn

    try:
        model = model_class()
    except Exception as error:
        _fail(3, "no se pudo crear el modelo; revise __init__.", error)
    if not isinstance(getattr(model, "layer2", None), nn.Linear):
        _fail(3, "self.layer2 debe ser una capa nn.Linear (de `hidden` entradas a 10 salidas).")
    if (model.layer2.in_features, model.layer2.out_features) != (128, 10):
        _fail(3, f"layer2 va de {model.layer2.in_features} a {model.layer2.out_features}; "
                 "debe ir de 128 (la capa oculta) a 10 (un valor por dígito).")  # fmt: skip
    try:
        out = model(torch.zeros(3, 784))
    except Exception as error:
        _fail(3, "el modelo falló al aplicarlo a un lote; revise forward.", error)
    if not isinstance(out, torch.Tensor):
        _fail(3, "forward todavía devuelve `...`: devuelva self.layer2(h).")
    if out.shape != (3, 10):
        _fail(3, f"para un lote de 3 imágenes la salida tiene forma {tuple(out.shape)}; "
                 "debe ser (3, 10).")  # fmt: skip
    with torch.no_grad():
        model.layer1.bias.fill_(-1.0)
        model.layer1.weight.zero_()
        relu_out = model(torch.zeros(1, 784))
    if not torch.allclose(relu_out, model.layer2.bias.detach().unsqueeze(0)):
        _fail(3, "falta la activación ReLU entre las dos capas: h = torch.relu(self.layer1(x)).")
    count = sum(p.numel() for p in model.parameters())
    _ok(3, f"salida de forma (3, 10) y {count:,} parámetros registrados.")


def check_torch_train_epoch(train_epoch, device) -> None:
    __tracebackhide__ = True
    import torch
    from torch import nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 16), nn.ReLU(), nn.Linear(16, 10)).to(device)
    start = copy.deepcopy(model)
    reference = copy.deepcopy(model)
    rng = np.random.default_rng(1)
    loader = [
        (torch.from_numpy(rng.random((16, 784), dtype=np.float32)),
         torch.from_numpy(rng.integers(0, 10, 16)))
        for _ in range(3)
    ]  # fmt: skip
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    try:
        result = train_epoch(model, loader, loss_fn, optimizer, device)
    except Exception as error:
        _fail(4, "la función falló al ejecutarse; revise las líneas TODO.", error)

    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    ref_losses = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(reference(x), y)
        ref_optimizer.zero_grad()
        loss.backward()
        ref_optimizer.step()
        ref_losses.append(loss.item())

    pairs = lambda a, b: zip(a.parameters(), b.parameters(), strict=True)  # noqa: E731
    if all(torch.equal(p, q) for p, q in pairs(model, start)):
        _fail(4, "los pesos no cambiaron: faltan loss.backward() (calcular los gradientes) "
                 "y optimizer.step() (actualizar los pesos).")  # fmt: skip
    if not all(torch.allclose(p, q, atol=1e-6) for p, q in pairs(model, reference)):
        _fail(4, "los pesos cambiaron, pero no como deberían. ¿Llama a optimizer.zero_grad() "
                 "antes de loss.backward() en cada lote? Sin eso, los gradientes se acumulan.")  # fmt: skip
    if not isinstance(result, float) or abs(result - float(np.mean(ref_losses))) > 1e-4:
        _fail(4, f"devolvió {result!r}; debe devolver la pérdida media de la época como float: "
                 "sume loss.item() de cada lote y divida entre el número de lotes.")  # fmt: skip
    _ok(4, f"los cinco pasos están en orden (pérdida media {result:.3f} en el caso de prueba).")


# --- JAX / Flax ----------------------------------------------------------------------------------


def check_jax_fit(fn) -> None:
    __tracebackhide__ = True
    try:
        w = fn()
    except Exception as error:
        _fail(1, "la función falló al ejecutarse; revise la línea TODO.", error)
    if w is None or w is Ellipsis:
        _fail(1, "la función todavía devuelve `...`: complete la línea TODO.")
    value = float(w)
    if abs(value - 3.0) > 0.05:
        _fail(1, f"w terminó en {value:.3f} y debería acercarse a 3.0: "
                 "g debe ser jax.grad(loss)(w).")  # fmt: skip
    _ok(1, f"el descenso de gradiente llevó w de 0 a {value:.3f}, igual que en PyTorch.")


def check_flax_mlp(model_class) -> None:
    __tracebackhide__ = True
    import jax.numpy as jnp
    from flax import nnx

    try:
        model = model_class(rngs=nnx.Rngs(0))
    except Exception as error:
        _fail(2, "no se pudo crear el modelo; revise __init__ (¿pasó rngs=rngs a la capa?).", error)
    layer = getattr(model, "layer2", None)
    if not isinstance(layer, nnx.Linear):
        _fail(2, "self.layer2 debe ser nnx.Linear(hidden, 10, rngs=rngs).")
    if (layer.in_features, layer.out_features) != (128, 10):
        _fail(2, f"layer2 va de {layer.in_features} a {layer.out_features}; debe ir de 128 a 10.")
    try:
        out = model(jnp.zeros((3, 784)))
    except Exception as error:
        _fail(2, "el modelo falló al aplicarlo a un lote; revise __call__.", error)
    if not hasattr(out, "shape"):
        _fail(2, "__call__ todavía devuelve `...`: devuelva self.layer2(h).")
    if out.shape != (3, 10):
        _fail(2, f"para un lote de 3 imágenes la salida tiene forma {out.shape}; debe ser (3, 10).")
    import jax

    count = sum(p.size for p in jax.tree.leaves(nnx.state(model, nnx.Param)))
    _ok(2, f"salida de forma (3, 10) y {count:,} parámetros, los mismos que en PyTorch.")


def check_flax_train_step(train_step, loss_fn) -> None:
    __tracebackhide__ = True
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.random((16, 784), dtype=np.float32))
    y = jnp.asarray(rng.integers(0, 10, 16), dtype=jnp.int32)

    class Small(nnx.Module):
        def __init__(self, *, rngs):
            self.layer1 = nnx.Linear(784, 16, rngs=rngs)
            self.layer2 = nnx.Linear(16, 10, rngs=rngs)

        def __call__(self, x):
            return self.layer2(nnx.relu(self.layer1(x)))

    model_class = Small
    model = model_class(rngs=nnx.Rngs(0))
    reference = model_class(rngs=nnx.Rngs(0))
    optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
    try:
        loss = train_step(model, optimizer, x, y)
    except Exception as error:
        _fail(3, "train_step falló; revise las dos líneas TODO.", error)
    ref_opt = nnx.Optimizer(reference, optax.sgd(0.1), wrt=nnx.Param)
    ref_loss, grads = nnx.value_and_grad(loss_fn)(reference, x, y)
    ref_opt.update(reference, grads)
    new = jax.tree.leaves(nnx.state(model, nnx.Param))
    expected = jax.tree.leaves(nnx.state(reference, nnx.Param))
    start = jax.tree.leaves(nnx.state(model_class(rngs=nnx.Rngs(0)), nnx.Param))
    if all(np.array_equal(a, b) for a, b in zip(new, start, strict=True)):
        _fail(3, "los pesos no cambiaron: falta optimizer.update(model, grads).")
    if not all(np.allclose(a, b, atol=1e-5) for a, b in zip(new, expected, strict=True)):
        _fail(3, "los pesos cambiaron, pero no como deberían: los gradientes deben venir de "
                 "nnx.value_and_grad(loss_fn)(model, x, y).")  # fmt: skip
    if loss is None or not np.isclose(float(loss), float(ref_loss), atol=1e-5):
        _fail(
            3, "train_step debe devolver la pérdida del lote (el primer valor de value_and_grad)."
        )
    _ok(3, f"un paso de entrenamiento compilado (pérdida {float(loss):.3f} en el caso de prueba).")


# --- Extra: a convolutional network ---------------------------------------------------------------


def check_as_images(fn) -> None:
    __tracebackhide__ = True
    import torch

    flat = torch.arange(3 * 784, dtype=torch.float32).reshape(3, 784)
    try:
        out = fn(flat)
    except Exception as error:
        _fail(1, "la función falló al ejecutarse; revise la línea TODO.", error)
    if out is None or out is Ellipsis:
        _fail(1, "la función todavía devuelve `...`: complete la línea TODO.")
    if not isinstance(out, torch.Tensor):
        _fail(1, f"debe devolver un tensor, no un {type(out).__name__}.")
    if tuple(out.shape) != (3, 1, 28, 28):
        _fail(1, f"para 3 imágenes la forma es {tuple(out.shape)} y debería ser (3, 1, 28, 28): "
                 "lote, canal, alto, ancho. Use x.reshape(-1, 1, 28, 28).")  # fmt: skip
    if not torch.equal(out.reshape(3, 784), flat):
        _fail(1, "la forma es correcta pero los píxeles quedaron en otro orden: use reshape, "
                 "no transpose ni permute.")  # fmt: skip
    _ok(1, "cada fila de 784 números es ahora una imagen de 1 canal de 28 por 28 píxeles.")


def check_torch_cnn(model_class) -> None:
    __tracebackhide__ = True
    import torch
    from torch import nn

    try:
        model = model_class()
    except Exception as error:
        _fail(2, "no se pudo crear el modelo; revise __init__.", error)
    conv2 = getattr(model, "conv2", None)
    if not isinstance(conv2, nn.Conv2d):
        _fail(2, "self.conv2 debe ser una capa nn.Conv2d (de 16 a 32 canales).")
    got = (conv2.in_channels, conv2.out_channels, conv2.kernel_size, conv2.padding)
    if got != (16, 32, (3, 3), (1, 1)):
        _fail(2, f"conv2 es Conv2d(in={got[0]}, out={got[1]}, kernel_size={got[2]}, "
                 f"padding={got[3]}); debe ser nn.Conv2d(16, 32, kernel_size=3, padding=1).")  # fmt: skip
    try:
        out = model(torch.zeros(2, 1, 28, 28))
    except Exception as error:
        _fail(2, "el modelo falló al aplicarlo a un lote; revise forward (¿aplicó conv2, "
                 "ReLU y pool a x, en ese orden?).", error)  # fmt: skip
    if not isinstance(out, torch.Tensor) or out.shape != (2, 10):
        shape = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        _fail(2, f"para un lote de 2 imágenes la salida es {shape}; debe ser (2, 10).")
    with torch.no_grad():
        before = model(torch.ones(1, 1, 28, 28)).clone()
        conv2.bias.add_(1.0)
        after = model(torch.ones(1, 1, 28, 28))
        conv2.bias.sub_(1.0)
    if torch.allclose(before, after):
        _fail(2, "forward no usa conv2: la segunda línea debe ser "
                 "x = self.pool(torch.relu(self.conv2(x))).")  # fmt: skip
    count = sum(p.numel() for p in model.parameters())
    _ok(2, f"salida de forma (2, 10) y {count:,} parámetros.")


def check_confusion(fn) -> None:
    __tracebackhide__ = True
    labels = np.array([0, 1, 1, 2, 7, 7, 7])
    predicted = np.array([0, 1, 7, 2, 7, 7, 7])  # un 1 leído como 7: la matriz no es simétrica
    try:
        m = fn(labels, predicted)
    except Exception as error:
        _fail(3, "la función falló al ejecutarse; revise la línea TODO.", error)
    if m is None or m is Ellipsis:
        _fail(3, "la función todavía devuelve `...`.")
    m = np.asarray(m)
    expected = np.zeros((10, 10), dtype=int)
    for y, p in zip(labels, predicted, strict=True):
        expected[y, p] += 1
    if m.sum() == 0:
        _fail(3, "la matriz quedó en ceros: dentro del ciclo sume 1 con m[y, p] += 1.")
    if not np.array_equal(m, expected) and np.array_equal(m, expected.T):
        _fail(3, "filas y columnas están al revés: la fila es la etiqueta verdadera (y) y la "
                 "columna la predicción (p): m[y, p] += 1.")  # fmt: skip
    if not np.array_equal(m, expected):
        _fail(3, "la matriz no es la esperada: para cada imagen sume 1 en m[y, p].")
    _ok(3, "en la diagonal están los aciertos; fuera de ella, las confusiones.")


# --- MPI (04-mpi) --------------------------------------------------------------------------------
# Each exercise is a script that the lesson writes with %%writefile; the check
# runs it with a few process counts (showing the run with 4 processes) and reads
# what the processes printed.

_TODO_LEFT = re.compile(r"\.\.\.\s*# TODO")


def _mpi_output(
    number: int, script: str, n: int, *, timeout: float = 60, show: bool = False
) -> str:
    __tracebackhide__ = True
    from course_dl import mpi

    path = Path(script)
    if not path.is_file():
        _fail(number, f"no existe {script}: ejecute antes la celda %%writefile del ejercicio.")
    if _TODO_LEFT.search(path.read_text(encoding="utf-8")):
        _fail(number, "todavía queda algún `...` sin reemplazar en las líneas TODO "
                      "(después de cambiarlo, ejecute otra vez la celda %%writefile).")  # fmt: skip
    try:
        return mpi.run(path, n, timeout=timeout, show=show)
    except mpi.MPIError as error:
        _fail(number, str(error))
    return ""  # not reached


def check_mpi_ring(script: str = "anillo.py") -> None:
    __tracebackhide__ = True
    for n in (4, 3):
        output = _mpi_output(1, script, n, timeout=15, show=n == 4)
        got = {int(m[1]): int(m[2]) for m in re.finditer(r"proceso (\d+): recibí (-?\d+)", output)}
        if sorted(got) != list(range(n)):
            _fail(1, f"con {n} procesos, no todos imprimieron su línea «proceso ...: recibí ...».")
        wrong = [r for r in range(n) if got[r] != (r - 1) % n]
        if wrong:
            r = wrong[0]
            _fail(1, f"con {n} procesos, el proceso {r} recibió {got[r]} y debía recibir "
                     f"{(r - 1) % n}, el rank de su vecino de la izquierda. La derecha es "
                     "(rank + 1) % size y la izquierda (rank - 1) % size.")  # fmt: skip
    _ok(1, "cada proceso recibió el rank de su vecino de la izquierda, con 4 y con 3 procesos.")


def check_mpi_pi(script: str = "pi.py") -> None:
    __tracebackhide__ = True
    for n in (4, 2):
        output = _mpi_output(2, script, n, show=n == 4)
        found = re.search(r"pi ≈ (-?[\d.]+|nan|None)", output)
        if found is None or found[1] in ("nan", "None"):
            _fail(2, f"con {n} procesos, el proceso 0 no imprimió un valor de pi. ¿Usó comm.reduce, "
                     "que deja la suma en el proceso 0?")  # fmt: skip
        value = float(found[1])
        if abs(value - n * np.pi) < 1e-3:
            _fail(2, f"con {n} procesos salió {value:.6f}, {n} veces pi: cada proceso sumó todos "
                     "los índices. Cada uno debe tomar solo range(rank, N, size).")  # fmt: skip
        if abs(value - np.pi) > 1e-6:
            _fail(2, f"con {n} procesos salió {value:.6f}, no pi. Revise que cada proceso tome "
                     "range(rank, N, size) y que total sume los `local` de todos con op=MPI.SUM.")  # fmt: skip
    _ok(2, f"pi = {value:.10f}, igual con 4 y con 2 procesos.")


def check_mpi_allreduce(script: str = "gradiente.py") -> None:
    __tracebackhide__ = True
    results = {}
    for n in (1, 4):
        output = _mpi_output(3, script, n, show=n == 4)
        ws = [float(m[1]) for m in re.finditer(r"proceso \d+: w = (-?[\d.]+|nan|inf)", output)]
        if len(ws) != n:
            _fail(3, f"con {n} procesos, no todos imprimieron su línea «proceso ...: w = ...».")
        if not np.all(np.isfinite(ws)) or max(ws) - min(ws) > 1e-9:
            _fail(3, f"con {n} procesos, cada uno terminó con un w distinto: {ws}. Todos deben "
                     "recibir la misma suma: Allreduce (no Reduce), con op=MPI.SUM.")  # fmt: skip
        results[n] = ws[0]
    if abs(results[1] - 3) > 0.05:
        _fail(3, f"w terminó en {results[1]:.4f}, lejos de 3: revise la llamada a Allreduce.")
    if abs(results[4] - results[1]) > 1e-9:
        _fail(3, f"con 4 procesos w = {results[4]:.6f} y con uno w = {results[1]:.6f}: deberían "
                 "coincidir. Sume los gradientes de todos con op=MPI.SUM.")  # fmt: skip
    _ok(3, f"con 1 y con 4 procesos, todos terminan en w = {results[4]:.6f}: el mismo modelo.")
