import pytest

from course_dl.measure import append_record, read_records, speedup, time_call


def test_time_call_separates_first_call_and_runs_sync_per_sample():
    events = []
    timing = time_call(
        lambda: events.append("call"),
        repeat=3,
        number=2,
        warmup=2,
        sync=lambda: events.append("sync"),
    )
    # 2 warm-up samples of one call each, then 3 samples of 2 calls each.
    assert events == ["call", "sync"] * 2 + ["call", "call", "sync"] * 3
    assert timing.first_call_s is not None and len(timing.samples_s) == 3
    assert "sync" in timing.timer


def test_time_call_without_warmup_has_no_first_call():
    assert time_call(lambda: None, repeat=2, warmup=0).first_call_s is None
    with pytest.raises(ValueError):
        time_call(lambda: None, repeat=0)


def test_records_round_trip(tmp_path):
    path = tmp_path / "r.jsonl"
    timing = time_call(lambda: sum(range(100)), repeat=3)
    append_record(path, case="demo", implementation="sum", params={"n": 100},
                  boundary="sum(range(n))", timing=timing, correct=True, metrics={"acc": 1.0})  # fmt: skip
    (record,) = read_records(path)
    assert record["samples_s"] == timing.samples_s and record["metrics"] == {"acc": 1.0}
    assert record["environment"]["usable_cpus"] >= 1
    assert read_records(tmp_path / "missing.jsonl") == []


def test_speedup_range_brackets_the_ratio():
    slow = time_call(lambda: sum(range(20000)), repeat=5)
    fast = time_call(lambda: sum(range(200)), repeat=5)
    ratio, low, high = speedup(slow, fast)
    assert low <= ratio <= high and ratio > 1
