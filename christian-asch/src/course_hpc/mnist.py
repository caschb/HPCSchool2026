"""Small MNIST classifiers trained with PyTorch on one CPU core: the Dask lesson's workload.

A hyperparameter sweep trains many independent models, one per task. Every
function a Dask worker runs lives here, in the installed package, because a
worker in another process or on another node imports the functions it runs.

Each training uses exactly one thread (``torch.set_num_threads(1)``). A worker
runs as many tasks at once as it has cores, so a training that started a
full-node thread pool would oversubscribe the node; one thread also makes a
result depend only on the configuration and the seed, which is what lets the
lesson check a distributed result against a serial rerun.
"""

from __future__ import annotations

import hashlib
import os
import socket
import time
import urllib.request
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
    directory), so workers on other nodes read the same file.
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

    Cached per process: a worker reads the file the first time one of its
    tasks needs it, and every later task in that process reuses the arrays.
    Workers only read: the file is downloaded beforehand, once, with
    ``download_mnist()``.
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


def sweep_grid(hidden: tuple[int, ...], learning_rates: tuple[float, ...]) -> list[dict[str, Any]]:
    """Every combination of hidden-layer size and learning rate, hidden size varying slowest."""
    return [{"hidden": h, "lr": float(lr)} for h in hidden for lr in learning_rates]


def train_and_score(
    hidden: int,
    lr: float,
    *,
    epochs: int = 1,
    train_size: int = 60_000,
    test_size: int = 10_000,
    batch_size: int = 128,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a 784-``hidden``-10 network with SGD (momentum 0.9) and score it on the test images.

    Returns the configuration together with the test accuracy, the seconds the
    training and scoring took, and the host that ran it.
    """
    import torch
    from torch import nn

    torch.set_num_threads(1)
    x_train, y_train, x_test, y_test = load_mnist()
    x = torch.from_numpy(x_train[:train_size])
    y = torch.from_numpy(y_train[:train_size])

    start = time.perf_counter()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, hidden), nn.ReLU(), nn.Linear(hidden, 10))
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    order = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        permutation = torch.randperm(len(x), generator=order)
        for i in range(0, len(x), batch_size):
            batch = permutation[i : i + batch_size]
            loss = loss_fn(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = model(torch.from_numpy(x_test[:test_size])).argmax(dim=1).numpy()
    accuracy = float(np.mean(predicted == y_test[:test_size]))
    return {
        "hidden": hidden,
        "lr": lr,
        "epochs": epochs,
        "train_size": train_size,
        "accuracy": accuracy,
        "seconds": time.perf_counter() - start,
        "host": socket.gethostname(),
    }


def train_chunk(configs: list[dict[str, Any]], **options: Any) -> list[dict[str, Any]]:
    """Train one model per configuration, in order: one Dask task's work.

    ``options`` (``epochs``, ``train_size``, ...) apply to every model.
    """
    return [train_and_score(**config, **options) for config in configs]


def best_result(results: list[dict[str, Any]]) -> dict[str, Any]:
    return max(results, key=lambda r: r["accuracy"])
