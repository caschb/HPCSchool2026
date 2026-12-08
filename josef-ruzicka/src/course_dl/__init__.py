"""Shared code for the PyTorch and Flax session of the Costa Rica HPC School 2026.

Both lessons import their data, measurement helpers, and checks from here, so
that each unit starts from working code and so that PyTorch and Flax are
compared on exactly the same inputs. Heavy optional dependencies (PyTorch, JAX,
Matplotlib) are imported only by the lessons and by the submodules that need
them; importing this package pulls in NumPy only.
"""

__version__ = "0.1.0"
