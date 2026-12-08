import pytest
from dask.distributed import Client, LocalCluster

from course_hpc.mnist import download_mnist, sweep_grid, train_chunk


@pytest.mark.parametrize(("length", "size"), [(10, 3), (9, 3), (2, 5), (0, 4)])
def test_chunks_are_consecutive_and_complete(unit_module, length, size):
    items = list(range(length))
    parts = unit_module("sweep.py").chunks(items, size)
    assert [x for part in parts for x in part] == items
    assert all(0 < len(part) <= size for part in parts)


@pytest.fixture(scope="module")
def client():
    download_mnist()
    # Separate worker processes, as on a cluster: functions must survive
    # being sent to another process, which threads in this process would not test.
    with (
        LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        Client(cluster) as c,
    ):
        yield c


# Tiny models: the check is about order and completeness, not about learning.
TINY = {"train_size": 256, "test_size": 500, "epochs": 1}


@pytest.mark.parametrize("per_task", [1, 3, 20])
def test_sweep_matches_serial_in_order(unit_module, client, per_task):
    configs = sweep_grid((8, 16), (0.01, 0.03, 0.1, 0.3, 1.0))
    got = unit_module("sweep.py").chunked_sweep(client, configs, per_task, **TINY)
    expected = train_chunk(configs, **TINY)
    assert [(r["hidden"], r["lr"]) for r in got] == [(c["hidden"], c["lr"]) for c in configs]
    # One thread and a fixed seed per model: the same machine gives the same accuracy.
    assert [r["accuracy"] for r in got] == [r["accuracy"] for r in expected]
