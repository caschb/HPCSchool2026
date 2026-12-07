import pytest


@pytest.mark.parametrize(
    ("cores", "workers", "expected"),
    [(20, 1, 20), (20, 4, 5), (20, 3, 6), (8, 8, 1), (20, 6, 3)],
)
def test_plan_threads_per_worker(unit_module, cores, workers, expected):
    plan = unit_module("plan.py")
    threads = plan.threads_per_worker(cores, workers)
    assert threads == expected
    assert threads * workers <= cores


@pytest.mark.parametrize(("cores", "workers"), [(4, 5), (0, 1), (4, 0)])
def test_plan_rejects_impossible_requests(unit_module, cores, workers):
    with pytest.raises(ValueError):
        unit_module("plan.py").threads_per_worker(cores, workers)


def test_plan_worker_environment_sets_every_pool(unit_module):
    plan = unit_module("plan.py")
    env = plan.worker_environment(5)
    assert env == dict.fromkeys(plan.THREAD_VARIABLES, "5")
