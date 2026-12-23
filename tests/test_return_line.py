import csv

from quality.return_line import OUT, TIMEOUT, WARMUP, replay


def test_update_and_single_retry():
    keys = list(range(WARMUP + 3))
    before = {i: "good" if i < WARMUP else "new" for i in keys}
    after = {**before, WARMUP: "defect"}
    trace, peak = replay(keys, before, after, 2, 2)
    assert peak == 2
    assert trace[-3]["result"] == "defect"
    assert trace[-3]["end"] == 2 * WARMUP + 21
    assert trace[-2]["retry"] == "new" and trace[-2]["result"] == "review"
    assert trace[-1]["reason"] == "overflow"
    trace, _ = replay(keys, before, after, None, 4)
    assert all(
        r["result"] == "review" and not r["retry"] and r["end"] - r["start"] == TIMEOUT
        for r in trace[-3:]
    )


def test_conservation():
    with (OUT / "trials.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 1800
    for r in data:
        assert int(r["peak"]) <= int(r["capacity"])
        assert sum(int(r[k]) for k in ("review", "good", "defect")) == 1725
        assert sum(
            int(r[k]) for k in ("timeout", "overflow", "returned_review", "no_update")
        ) == int(r["review"])
        assert (
            sum(int(r[k]) for k in ("correct", "bad_pass", "good_reject", "review"))
            == 1725
        )
        assert "/test/good/" not in r["item"]
        if r["delay"] == "offline":
            assert int(r["recheck"]) == 0
            assert r["new_review"] == r["new_count"]
