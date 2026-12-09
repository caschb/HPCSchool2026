"""Small CIFAR-10 convolutional networks trained with PyTorch: the Optuna lesson's workload.

Hyperparameter optimization trains many independent models and compares them,
so the data are split three ways (``load_splits``): models learn from
``train``, are compared on ``validation``, and only the final choice is
scored, once, on ``test``. CIFAR-10 ships only a training and a test set; the
validation set is carved out of the training images.

On a GPU every image stays on the device as ``uint8`` (180 MB for all of
CIFAR-10), and batches are normalized and augmented there: a free Colab
machine has one CPU core, which could not feed the GPU through a data loader.
Without a GPU the same code runs on the CPU, much more slowly.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tarfile
import time
import urllib.request
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from course_hpc.config import data_dir

CIFAR_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
VALIDATION_SIZE = 5_000
SPLIT_SEED = 0
# Per-channel mean and standard deviation of the CIFAR-10 training images.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def cifar_path() -> Path:
    return data_dir() / "cifar10.npz"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_cifar() -> Path:
    """Download CIFAR-10 (163 MB) once and keep it as one ``.npz`` file of ``uint8`` arrays.

    The data directory is on storage every node sees (on Kabré, the home
    directory), so trials on other nodes read the same file.
    """
    path = cifar_path()
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Names of their own per process: several processes may download at once.
    archive = path.with_suffix(f".tar.gz.part{os.getpid()}")
    print(f"downloading CIFAR-10 (163 MB) to {path} ...", flush=True)
    try:
        with urllib.request.urlopen(CIFAR_URL, timeout=120) as response, archive.open("wb") as f:
            while block := response.read(1 << 20):
                f.write(block)
        if _sha256(archive) != CIFAR_SHA256:
            raise RuntimeError(
                f"the download from {CIFAR_URL} does not match the expected checksum"
            )
        batches = {}
        # The archive holds Python pickles; it is unpickled only after its checksum matched.
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if name.startswith(("data_batch_", "test_batch")):
                    file = tar.extractfile(member)
                    assert file is not None
                    batches[name] = pickle.load(file, encoding="bytes")
        train = [batches[f"data_batch_{i}"] for i in range(1, 6)]
        partial = path.with_suffix(f".part{os.getpid()}.npz")
        np.savez(
            partial,
            x_train=np.concatenate([b[b"data"] for b in train]).reshape(-1, 3, 32, 32),
            y_train=np.concatenate([b[b"labels"] for b in train]).astype(np.int64),
            x_test=batches["test_batch"][b"data"].reshape(-1, 3, 32, 32),
            y_test=np.asarray(batches["test_batch"][b"labels"], dtype=np.int64),
        )
        partial.replace(path)
    finally:
        archive.unlink(missing_ok=True)
    return path


@cache
def load_splits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """``{"train": (x, y), "validation": (x, y), "test": (x, y)}``: 45 000, 5 000 and 10 000 images.

    Images are ``uint8`` arrays of shape ``(n, 3, 32, 32)``; labels are 0-9,
    named in ``CLASSES``. The 50 000 CIFAR-10 training images are shuffled
    with a fixed seed and the last 5 000 become the validation set, so every
    process (and every learner) gets the same split.
    """
    path = cifar_path()
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run course_hpc.cifar.download_cifar() first")
    with np.load(path) as f:
        x_train, y_train, x_test, y_test = (
            f[k] for k in ("x_train", "y_train", "x_test", "y_test")
        )
    order = np.random.default_rng(SPLIT_SEED).permutation(len(x_train))
    train, validation = order[:-VALIDATION_SIZE], order[-VALIDATION_SIZE:]
    return {
        "train": (x_train[train], y_train[train]),
        "validation": (x_train[validation], y_train[validation]),
        "test": (x_test, y_test),
    }


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@cache
def _on_device(device: str) -> dict[str, tuple[Any, Any]]:
    import torch

    return {
        split: (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device))
        for split, (x, y) in load_splits().items()
    }


def make_model(width: int, dropout: float = 0.0):
    """Three convolutional stages (``width``, ``2*width``, ``4*width`` channels) and a linear layer."""
    from torch import nn

    def block(channels_in: int, channels_out: int) -> list:
        return [
            nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
        ]

    return nn.Sequential(
        *block(3, width),
        *block(width, width),
        nn.MaxPool2d(2),
        *block(width, 2 * width),
        *block(2 * width, 2 * width),
        nn.MaxPool2d(2),
        *block(2 * width, 4 * width),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(4 * width, 10),
    )


def augment_batch(images, generator):
    """Random crops (after padding by 4 pixels) and horizontal flips, done on the images' device."""
    import torch
    import torch.nn.functional as F

    n = len(images)
    padded = F.pad(images, (4, 4, 4, 4), mode="reflect")
    shift_y = torch.randint(0, 9, (n,), device=images.device, generator=generator)
    shift_x = torch.randint(0, 9, (n,), device=images.device, generator=generator)
    span = torch.arange(32, device=images.device)
    rows = (shift_y[:, None] + span)[:, None, :, None]
    cols = (shift_x[:, None] + span)[:, None, None, :]
    batch = torch.arange(n, device=images.device)[:, None, None, None]
    channel = torch.arange(3, device=images.device)[None, :, None, None]
    cropped = padded[batch, channel, rows, cols]
    flip = torch.rand(n, device=images.device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], cropped.flip(3), cropped)


def train_and_score(
    width: int,
    lr: float,
    *,
    batch_size: int = 128,
    weight_decay: float = 0.0,
    optimizer: str = "adamw",
    momentum: float = 0.9,
    dropout: float = 0.0,
    augment: bool = False,
    epochs: int = 4,
    train_size: int = 10_000,
    eval_size: int | None = None,
    evaluate: tuple[str, ...] = ("validation",),
    on_epoch: Callable[[int, float], None] | None = None,
    seed: int = 0,
    device: str | None = None,
) -> dict[str, Any]:
    """Train a CNN (``make_model``) on the first ``train_size`` training images and score it.

    ``optimizer`` is ``"adamw"`` or ``"sgd"`` (``momentum`` applies to SGD
    only); the learning rate rises to ``lr`` and decays again over the
    training (one-cycle schedule). After training, the model is scored on the
    first ``eval_size`` images (all, if ``None``) of each split named in
    ``evaluate``; the test set is scored only when asked for by name.

    ``on_epoch(epoch, accuracy)``, if given, is called after every epoch
    (counted from 0) with the accuracy on ``evaluate[0]``. It may raise an
    exception to stop the training early; Optuna's pruning does that.

    ``device`` is ``"cuda"`` or ``"cpu"``; by default the GPU when there is
    one. On the CPU a rerun with the same arguments gives the same result; on
    a GPU, results can differ in the last digits.

    Returns ``{"accuracy": {split: fraction correct}, "correct": {split:
    boolean array}, "predicted": {split: class per image}, "seconds": ...,
    "epochs": ..., "device": ...}``.
    """
    import torch
    from torch import nn

    device = device or default_device()
    on_gpu = device.startswith("cuda")
    data = _on_device(device)
    x_train, y_train = data["train"]
    x_train, y_train = x_train[:train_size], y_train[:train_size]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def normalized(images):
        return (images.float() / 255 - mean) / std

    start = time.perf_counter()
    torch.manual_seed(seed)
    model = make_model(width, dropout).to(device, memory_format=torch.channels_last)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer!r}: use 'adamw' or 'sgd'")
    steps_per_epoch = -(-len(x_train) // batch_size)
    # cycle_momentum=False: the momentum stays the hyperparameter it was given.
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps_per_epoch, cycle_momentum=False
    )
    # Half precision on the GPU (its tensor cores); the scaler keeps small gradients from rounding to 0.
    scaler = torch.amp.GradScaler(device="cuda", enabled=on_gpu)
    loss_fn = nn.CrossEntropyLoss()
    order = torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=device).manual_seed(seed)

    def predict(split: str) -> np.ndarray:
        images, _ = data[split]
        images = images[:eval_size]
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=on_gpu):
            for i in range(0, len(images), 1000):
                batch = normalized(images[i : i + 1000]).contiguous(
                    memory_format=torch.channels_last
                )
                out.append(model(batch).argmax(dim=1))
        model.train()
        return torch.cat(out).cpu().numpy()

    def labels(split: str) -> np.ndarray:
        return data[split][1][:eval_size].cpu().numpy()

    for epoch in range(epochs):
        permutation = torch.randperm(len(x_train), generator=order).to(device)
        for i in range(0, len(x_train), batch_size):
            batch = permutation[i : i + batch_size]
            images = x_train[batch]
            if augment:
                images = augment_batch(images, noise)
            images = normalized(images).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", enabled=on_gpu):
                loss = loss_fn(model(images), y_train[batch])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            schedule.step()
        if on_epoch is not None:
            on_epoch(epoch, float(np.mean(predict(evaluate[0]) == labels(evaluate[0]))))
    predicted = {split: predict(split) for split in evaluate}
    correct = {split: predicted[split] == labels(split) for split in evaluate}
    return {
        "accuracy": {split: float(c.mean()) for split, c in correct.items()},
        "correct": correct,
        "predicted": predicted,
        "seconds": time.perf_counter() - start,
        "epochs": epochs,
        "device": device,
    }
