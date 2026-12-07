import json

import numpy as np
import pytest

from course_hpc import checks
from course_hpc.measure import Record, append_records, read_records, summary_rows, time_call


def test_time_call_separates_first_call_and_runs_setup_and_sync_per_sample():
    events = []
    timing = time_call(
        lambda: events.append("call"),
        repeat=3,
        number=2,
        warmup=2,
        setup=lambda: events.append("setup"),
        sync=lambda: events.append("sync"),
    )
    # 2 warm-up samples of one call each, then 3 samples of 2 calls each.
    assert events == ["setup", "call", "sync"] * 2 + ["setup", "call", "call", "sync"] * 3
    assert timing.first_call_s is not None
    assert len(timing.samples_s) == 3


def test_time_call_without_warmup_reports_no_first_call():
    timing = time_call(lambda: None, repeat=2, warmup=0)
    assert timing.first_call_s is None


def test_records_round_trip_and_reject_incomplete_lines(tmp_path):
    path = tmp_path / "results.jsonl"
    timing = time_call(lambda: sum(range(100)), repeat=3)
    append_records(
        path, [Record("demo", "builtin-sum", {"n": 100}, "sum(range(n))", timing, correct=True)]
    )
    (record,) = read_records(path)
    assert record["samples_s"] == timing.samples_s
    assert record["environment"]["usable_cpus"] >= 1
    assert summary_rows([record])[0]["n"] == 100

    with path.open("a") as f:
        f.write(json.dumps({"schema": "course-hpc/measurement/1", "case": "x"}) + "\n")
    with pytest.raises(ValueError, match=":2: measurement record is missing"):
        read_records(path)


def test_compare_names_the_kind_of_failure():
    expected = np.ones((3, 3))
    assert "shape" in checks.compare(np.ones((3, 2)), expected).message
    bad = expected.copy()
    bad[1, 2] = np.nan
    assert "NaN" in checks.compare(bad, expected).message
    assert "dtype" in checks.compare(expected.astype(np.float32), expected).message
    off = expected.copy()
    off[2, 0] += 1e-6
    result = checks.compare(off, expected, rtol=1e-9)
    assert not result.passed and result.worst_index == (2, 0)
