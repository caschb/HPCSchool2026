from itertools import pairwise

import numpy as np
import pytest

from course_hpc import heat
from course_hpc.distributed import block_range, local_interior_sum


@pytest.mark.parametrize("n", [0, 1, 7, 10, 1001])
@pytest.mark.parametrize("parts", [1, 2, 3, 4, 16])
def test_blocks_cover_the_range_exactly_and_differ_by_at_most_one(n, parts):
    blocks = [block_range(n, parts, i) for i in range(parts)]
    assert blocks[0][0] == 0 and blocks[-1][1] == n
    assert all(a[1] == b[0] for a, b in pairwise(blocks))
    sizes = [stop - start for start, stop in blocks]
    assert max(sizes) - min(sizes) <= 1


def test_partitioned_sum_matches_serial_total():
    u = heat.hot_spot(101)
    h = heat.grid_spacing(101)
    total = sum(local_interior_sum(u, 3, i) for i in range(3)) * h * h
    assert total == pytest.approx(heat.total_heat(u), rel=1e-13)
    assert np.isfinite(total)
