"""Small MNIST classifiers trained with PyTorch on one CPU core: the Optuna lesson's workload.

Hyperparameter optimization trains many independent models and compares them,
so the data are split three ways (``load_splits``): models learn from
``train``, are compared on ``validation``, and only the final choice is
scored, once, on ``test``. MNIST ships only a training and a test set; the
validation set is carved out of the training images.

Each training uses exactly one thread (``torch.set_num_threads(1)``). Trials
that run in parallel processes then share the cores without oversubscribing
them, and a result depends only on the hyperparameters and the seed, so a
rerun on the same machine reproduces it exactly.
"""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from course_hpc.config import data_dir

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def mnist_path() -> Path:
    return data_dir() / "mnist.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_mnist() -> Path:
    """Download MNIST (11 MB) once into the course data directory; return its path.

    The data directory is on storage every node sees (on Kabré, the home
    directory), so trials on other nodes read the same file.
    """
    path = mnist_path()
    if path.is_file() and _sha256(path) == MNIST_SHA256:
        return path
    # A name of its own per process: several processes may download at once.
    partial = path.with_suffix(f".part{os.getpid()}")
    print(f"downloading MNIST (11 MB) to {path} ...", flush=True)
    with urllib.request.urlopen(MNIST_URL, timeout=60) as response, partial.open("wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if _sha256(partial) != MNIST_SHA256:
        partial.unlink()
        raise RuntimeError(f"the download from {MNIST_URL} does not match the expected checksum")
    partial.replace(path)
    return path


@cache
def load_mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(x_train, y_train, x_test, y_test)``: images as rows of 784 floats in [0, 1], labels 0-9.

    Cached per process: the file is read once, the first time a training needs
    it. Parallel workers only read: the file is downloaded beforehand, once,
    with ``download_mnist()``.
    """
    path = mnist_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run course_hpc.mnist.download_mnist() first")
    with np.load(path) as f:
        x_train, y_train, x_test, y_test = (
            f[k] for k in ("x_train", "y_train", "x_test", "y_test")
        )

    def images(x: np.ndarray) -> np.ndarray:
        return (x.reshape(len(x), -1) / np.float32(255)).astype(np.float32)

    return images(x_train), y_train.astype(np.int64), images(x_test), y_test.astype(np.int64)


VALIDATION_SIZE = 10_000
SPLIT_SEED = 0


@cache
def load_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{"train": (x, y), "validation": (x, y), "test": (x, y)}``: 50 000, 10 000 and 10 000 images.

    The 60 000 MNIST training images are shuffled with a fixed seed and the
    last 10 000 become the validation set, so every process (and every
    learner) gets the same split. The test set is MNIST's own.
    """
    x_train, y_train, x_test, y_test = load_mnist()
    order = np.random.default_rng(SPLIT_SEED).permutation(len(x_train))
    train, validation = order[:-VALIDATION_SIZE], order[-VALIDATION_SIZE:]
    return {
        "train": (x_train[train], y_train[train]),
        "validation": (x_train[validation], y_train[validation]),
        "test": (x_test, y_test),
    }


def train_and_score(
    hidden: int,
    lr: float,
    *,
    batch_size: int = 128,
    weight_decay: float = 0.0,
    optimizer: str = "adam",
    momentum: float = 0.9,
    epochs: int = 3,
    train_size: int = 10_000,
    evaluate: tuple[str, ...] = ("validation",),
    on_epoch: Callable[[int, float], None] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a 784-``hidden``-10 network on the first ``train_size`` training images and score it.

    ``optimizer`` is ``"adam"`` or ``"sgd"`` (``momentum`` applies to SGD
    only). After training, the model is scored on each split named in
    ``evaluate``; the test set is scored only when asked for by name.

    ``on_epoch(epoch, accuracy)``, if given, is called after every epoch
    (counted from 0) with the accuracy on ``evaluate[0]``. It may raise an
    exception to stop the training early; Optuna's pruning does that.

    Returns ``{"accuracy": {split: fraction correct}, "correct": {split:
    boolean array, one entry per image}, "seconds": ..., "epochs": ...}``.
    """
    import torch
    from torch import nn

    torch.set_num_threads(1)
    splits = load_splits()
    x_train, y_train = splits["train"]
    x = torch.from_numpy(x_train[:train_size])
    y = torch.from_numpy(y_train[:train_size])

    start = time.perf_counter()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}: use 'adam' or 'sgd'")
    loss_fn = nn.CrossEntropyLoss()
    order = torch.Generator().manual_seed(seed)

    def correct(split: str) -> np.ndarray:
        images, labels = splits[split]
        with torch.no_grad():
            predicted = model(torch.from_numpy(images)).argmax(dim=1).numpy()
        return predicted == labels

    for epoch in range(epochs):
        permutation = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), batch_size):
            batch = permutation[i : i + batch_size]
            loss = loss_fn(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if on_epoch is not None:
            on_epoch(epoch, float(correct(evaluate[0]).mean()))
    scored = {split: correct(split) for split in evaluate}
    return {
        "accuracy": {split: float(c.mean()) for split, c in scored.items()},
        "correct": scored,
        "seconds": time.perf_counter() - start,
        "epochs": epochs,
    }
