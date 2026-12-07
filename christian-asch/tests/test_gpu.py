import numpy as np
import pytest

from course_hpc import checks, heat

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("mapping", ["rows", "columns"])
@pytest.mark.parametrize("shape", [(3, 3), (33, 65), (65, 33), (256, 256)])
@pytest.mark.parametrize("block", [(32, 8), (8, 32), (1, 64)])
def test_reference_kernel_matches_numpy_for_both_mappings(mapping, shape, block):
    from course_hpc import gpu

    u = np.random.default_rng(0).random(shape)
    expected = np.full(shape, 7.0)
    heat.step_numpy(u, expected, 0.2)
    size = shape[0] * shape[1]
    buffer = cp.full(size + 1024, 7.0)
    out = buffer[:size].reshape(shape)
    gpu.heat_step_kernel(cp.asarray(u), out, 0.2, block=block, mapping=mapping)
    checks.assert_matches(cp.asnumpy(out), expected, rtol=0, atol=1e-15)
    assert bool((buffer[size:] == 7.0).all())


def test_mappings_give_bitwise_identical_results():
    from course_hpc import gpu

    a = cp.asarray(heat.hot_spot(300))
    rows, cols = a.copy(), a.copy()
    gpu.heat_step_kernel(a, rows, 0.2, mapping="rows")
    gpu.heat_step_kernel(a, cols, 0.2, mapping="columns")
    assert bool((rows == cols).all())


def test_device_timing_records_events_and_first_call():
    from course_hpc import gpu

    a = cp.ones(1000)
    t = gpu.time_device(lambda: cp.multiply(a, 2.0, out=a), repeat=3)
    assert t.timer == "cupy.cuda.Event" and t.first_call_s is not None and len(t.samples_s) == 3
