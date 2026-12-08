"""The lesson checks accept a correct answer and explain an unfinished one."""

import numpy as np
import pytest

from course_dl import exercises
from course_dl.exercises import ExerciseNotDone

torch = pytest.importorskip("torch")
nn = torch.nn


def test_require_names_the_missing_exercises():
    exercises._done.clear()
    with pytest.raises(ExerciseNotDone, match="los ejercicios 3 y 4: complételos"):
        exercises.require(3, 4)
    exercises._done.add(3)
    with pytest.raises(ExerciseNotDone, match="el ejercicio 4: complételo"):
        exercises.require(3, 4)
    exercises._done.add(4)
    exercises.require(3, 4)


def test_unfinished_blank_gets_a_hint():
    def to_device(images):
        return ...

    with pytest.raises(ExerciseNotDone, match="todavía devuelve"):
        exercises.check_torch_to_device(to_device, "cpu")


def test_torch_answers_pass():
    exercises.check_torch_to_device(lambda images: torch.from_numpy(images[:5]).to("cpu"), "cpu")

    def fit():
        xs = torch.linspace(-1, 1, 20)
        ts = 3 * xs
        w = torch.tensor(0.0, requires_grad=True)
        for _ in range(100):
            loss = ((w * xs - ts) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                w -= 0.1 * w.grad
            if _ < 99:
                w.grad.zero_()
        return w

    exercises.check_torch_fit(fit)

    class MLP(nn.Module):
        def __init__(self, hidden=128):
            super().__init__()
            self.layer1 = nn.Linear(784, hidden)
            self.layer2 = nn.Linear(hidden, 10)

        def forward(self, x):
            return self.layer2(torch.relu(self.layer1(x)))

    exercises.check_torch_mlp(MLP)

    def train_epoch(model, loader, loss_fn, optimizer, device):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / len(loader)

    exercises.check_torch_train_epoch(train_epoch, "cpu")


def test_torch_epoch_without_zero_grad_is_explained():
    def train_epoch(model, loader, loss_fn, optimizer, device):
        total = 0.0
        for x, y in loader:
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
        return total / len(loader)

    with pytest.raises(ExerciseNotDone, match="zero_grad"):
        exercises.check_torch_train_epoch(train_epoch, "cpu")


def test_flax_answers_pass():
    jax = pytest.importorskip("jax")
    nnx = pytest.importorskip("flax.nnx")
    optax = pytest.importorskip("optax")
    jnp = jax.numpy

    def fit():
        xs = jnp.linspace(-1, 1, 20)
        ts = 3 * xs

        def loss(w):
            return jnp.mean((w * xs - ts) ** 2)

        w = 0.0
        for _ in range(100):
            w = w - 0.1 * jax.grad(loss)(w)
        return w

    exercises.check_jax_fit(fit)

    class MLP(nnx.Module):
        def __init__(self, hidden=128, *, rngs):
            self.layer1 = nnx.Linear(784, hidden, rngs=rngs)
            self.layer2 = nnx.Linear(hidden, 10, rngs=rngs)

        def __call__(self, x):
            return self.layer2(nnx.relu(self.layer1(x)))

    exercises.check_flax_mlp(MLP)

    def loss_fn(model, x, y):
        return optax.softmax_cross_entropy_with_integer_labels(model(x), y).mean()

    @nnx.jit
    def train_step(model, optimizer, x, y):
        loss, grads = nnx.value_and_grad(loss_fn)(model, x, y)
        optimizer.update(model, grads)
        return loss

    exercises.check_flax_train_step(train_step, loss_fn)
    assert np.isfinite(
        float(loss_fn(MLP(rngs=nnx.Rngs(0)), jnp.zeros((2, 784)), jnp.zeros(2, int)))
    )


def test_extra_answers_pass():
    exercises.check_as_images(lambda x: x.reshape(-1, 1, 28, 28))

    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2)
            self.head = nn.Linear(32 * 7 * 7, 10)

        def forward(self, x):
            x = self.pool(torch.relu(self.conv1(x)))
            x = self.pool(torch.relu(self.conv2(x)))
            return self.head(x.flatten(1))

    exercises.check_torch_cnn(CNN)

    def confusion_matrix(labels, predicted):
        m = np.zeros((10, 10), dtype=int)
        for y, p in zip(labels, predicted, strict=True):
            m[y, p] += 1
        return m

    exercises.check_confusion(confusion_matrix)


def test_transposed_confusion_is_explained():
    def confusion_matrix(labels, predicted):
        m = np.zeros((10, 10), dtype=int)
        for y, p in zip(labels, predicted, strict=True):
            m[p, y] += 1
        return m

    with pytest.raises(ExerciseNotDone, match="al revés"):
        exercises.check_confusion(confusion_matrix)
