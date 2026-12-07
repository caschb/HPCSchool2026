import pytest


def test_gpu_total_includes_transfers_once(unit_module):
    offload = unit_module("offload.py")
    assert offload.gpu_total_s(10, 0.002, 0.05) == pytest.approx(0.07)
    assert offload.gpu_total_s(0, 0.002, 0.05) == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("cpu", "gpu", "transfer", "expected"),
    [
        (0.010, 0.001, 0.046, 6),  # 5 steps: 0.051 vs 0.050; 6 steps: 0.052 vs 0.060
        (0.010, 0.001, 0.0, 1),
        (0.010, 0.001, 0.001, 1),
        (0.010, 0.002, 1.0, 126),
        (0.001, 0.001, 0.01, None),  # same per-step speed never recovers the transfer
        (0.001, 0.002, 0.0, None),
    ],
)
def test_break_even(unit_module, cpu, gpu, transfer, expected):
    offload = unit_module("offload.py")
    k = offload.break_even_steps(cpu, gpu, transfer)
    assert k == expected
    if k is not None:
        assert offload.gpu_total_s(k, gpu, transfer) < k * cpu
        if k > 1:
            assert offload.gpu_total_s(k - 1, gpu, transfer) >= (k - 1) * cpu
