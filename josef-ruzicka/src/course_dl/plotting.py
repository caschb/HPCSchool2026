"""Small Matplotlib helpers shared by the lessons."""

from __future__ import annotations

import numpy as np


def show_digits(images, labels, predicted=None, *, n: int = 10, title: str = ""):
    """Draw ``n`` MNIST images (784 values each) with their label.

    With ``predicted``, each title reads ``label -> prediction`` and wrong
    predictions are drawn in red.
    """
    import matplotlib.pyplot as plt

    images = np.asarray(images)[:n].reshape(-1, 28, 28)
    labels = np.asarray(labels)[:n]
    fig, axes = plt.subplots(1, len(images), figsize=(1.1 * len(images), 1.5))
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.imshow(images[i], cmap="gray_r")
        ax.set_xticks([]), ax.set_yticks([])
        if predicted is None:
            ax.set_title(str(labels[i]), fontsize=10)
        else:
            p = int(np.asarray(predicted)[i])
            ax.set_title(f"{labels[i]}→{p}", fontsize=10, color="C3" if p != labels[i] else "black")
    if title:
        fig.suptitle(title, fontsize=10, y=1.08)
    plt.show()
