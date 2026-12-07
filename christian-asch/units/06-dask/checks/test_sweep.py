import numpy as np
import pytest
from dask.distributed import Client, LocalCluster

from course_hpc.distributed import ensemble_member, ensemble_r_values


@pytest.mark.parametrize(("length", "size"), [(10, 3), (9, 3), (2, 5), (0, 4)])
def test_chunks_are_consecutive_and_complete(unit_module, length, size):
    items = list(range(length))
    parts = unit_module("sweep.py").chunks(items, size)
    assert [x for part in parts for x in part] == items
    assert all(0 < len(part) <= size for part in parts)


@pytest.fixture(scope="module")
def client():
    # Separate worker processes, as on a cluster: functions must survive
    # being sent to another process, which threads in this process would not test.
    with (
        LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True, dashboard_address=None
        ) as cluster,
        Client(cluster) as c,
    ):
        yield c


@pytest.mark.parametrize("per_task", [1, 3, 20])
def test_sweep_matches_serial_in_order(unit_module, client, per_task):
    r_values = list(ensemble_r_values(10))
    got = unit_module("sweep.py").chunked_sweep(client, 32, 20, r_values, per_task)
    expected = np.array([ensemble_member(32, 20, r) for r in r_values])
    np.testing.assert_array_equal(got, expected)
