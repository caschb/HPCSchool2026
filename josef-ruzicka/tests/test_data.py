import numpy as np
import pytest

from course_dl import data


@pytest.fixture(scope="module")
def mnist():
    try:
        return data.mnist(quick=True)
    except OSError as error:  # no network and no cached copy
        pytest.skip(f"MNIST is not available: {error}")


def test_mnist_shapes_types_and_ranges(mnist):
    x_train, y_train, x_test, y_test = mnist
    assert x_train.shape == (6000, 784) and x_test.shape == (1000, 784)
    assert x_train.dtype == np.float32 and y_train.dtype == np.int64
    assert x_train.min() >= 0.0 and x_train.max() <= 1.0
    assert set(np.unique(y_train)) == set(range(10))
    assert y_test.shape == (1000,)


def test_mnist_is_cached_and_checked(mnist):
    path = data.mnist_path()
    assert path.is_file()
    assert data.download_mnist(quiet=True) == path  # no second download


def test_batches_cover_the_data_once_and_keep_the_last_small_batch():
    x, y = np.arange(100, dtype=np.float32).reshape(50, 2), np.arange(50)
    sizes = [len(xb) for xb, _ in data.batches(x, y, 16)]
    assert sizes == [16, 16, 16, 2]
    assert [len(xb) for xb, _ in data.batches(x, y, 16, drop_last=True)] == [16, 16, 16]
    shuffled = np.concatenate([yb for _, yb in data.batches(x, y, 16, shuffle=True, seed=1)])
    assert sorted(shuffled) == sorted(y)
    first = next(data.batches(x, y, 16, shuffle=True, seed=1))[0]
    again = next(data.batches(x, y, 16, shuffle=True, seed=1))[0]
    np.testing.assert_array_equal(first, again)
