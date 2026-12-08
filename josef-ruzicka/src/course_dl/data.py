"""MNIST for both lessons, and the minibatches that feed it to a model.

MNIST is 70 000 grey-scale images of handwritten digits, 28x28 pixels, with
their label 0-9. It is downloaded once (11 MB) into ``cache/mnist.npz`` of the
course directory and read from there afterwards, so the lessons run on a
compute node without internet once the setup scripts (or ``uv run course-dl
data``) have fetched it. PyTorch and Flax read the *same* arrays, which is what
makes their comparison a fair one.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

QUICK = os.environ.get("COURSE_DL_QUICK") == "1"

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def course_dir() -> Path:
    """The course directory: ``COURSE_HOME``, else the checkout this package is installed from."""
    if os.environ.get("COURSE_HOME"):
        return Path(os.environ["COURSE_HOME"])
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").is_file():
        return checkout
    return Path.home() / ".cache" / "course-dl"


def mnist_path() -> Path:
    return course_dir() / "cache" / "mnist.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_mnist(path: str | Path | None = None, *, quiet: bool = False) -> Path:
    """Download MNIST once, check it, and return its path. Does nothing if it is already there."""
    path = Path(path) if path is not None else mnist_path()
    if path.is_file() and _sha256(path) == MNIST_SHA256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    if not quiet:
        print(f"downloading MNIST (11 MB) to {path} ...", flush=True)
    with urllib.request.urlopen(MNIST_URL, timeout=60) as response, partial.open("wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if _sha256(partial) != MNIST_SHA256:
        partial.unlink()
        raise RuntimeError(f"the MNIST download from {MNIST_URL} is corrupt; try again")
    partial.replace(path)
    return path


def mnist(*, quick: bool | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(x_train, y_train, x_test, y_test)``.

    Images are flattened to 784 ``float32`` values in [0, 1] (one per pixel);
    labels are ``int64`` digits 0-9. 60 000 training and 10 000 test images, or
    6 000 and 1 000 with ``COURSE_DL_QUICK=1``.
    """
    quick = QUICK if quick is None else quick
    with np.load(download_mnist(quiet=False)) as d:
        arrays = [d["x_train"], d["y_train"], d["x_test"], d["y_test"]]
    if quick:
        arrays = [arrays[0][:6000], arrays[1][:6000], arrays[2][:1000], arrays[3][:1000]]
    x_train, y_train, x_test, y_test = arrays
    as_float = lambda x: (x.reshape(len(x), 28 * 28) / 255.0).astype(np.float32)  # noqa: E731
    return as_float(x_train), y_train.astype(np.int64), as_float(x_test), y_test.astype(np.int64)


def batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = 0,
    drop_last: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Minibatches as NumPy arrays; a different ``seed`` per epoch reshuffles."""
    order = np.arange(len(x))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    for start in range(0, len(x), batch_size):
        chosen = order[start : start + batch_size]
        if drop_last and len(chosen) < batch_size:
            return
        yield x[chosen], y[chosen]


def bench_config() -> dict[str, int]:
    """The one benchmark both lessons use, so that their numbers can be compared.

    ``COURSE_DL_QUICK=1`` shrinks it for automated checks.
    """
    if QUICK:
        return {"hidden": 128, "batch_size": 256, "epochs": 2}
    return {"hidden": 128, "batch_size": 256, "epochs": 5}
