import csv
from pathlib import Path

import numpy as np

from quality.dual import TEXTURES, combine, fit


def read(name):
    with Path("benchmarks/edge", name + ".csv").open() as f:
        return list(csv.DictReader(f))


def test_replayed_detector():
    r = read("relative")
    checks = read("replay")
    assert len(r) == len(checks) == 1725
    assert {(x["product"], x["path"]) for x in r} == {
        (x["product"], x["path"]) for x in read("small")
    }
    assert len({x["product"] for x in r}) == 15
    for x, y in zip(r, checks, strict=True):
        assert (x["product"], x["path"], x["reject"]) == (
            y["product"],
            y["path"],
            y["reject"],
        )
        assert int(x["defect"]) == int("/good/" not in x["path"])
        assert int(x["bytes"]) < 15_000_000
        assert int(y["reject"]) == (float(y["score"]) > float(y["threshold"]))
        assert 0 < float(y["model_ms"]) < float(y["file_ms"])
    assert sum(x["reject"] == x["defect"] for x in r) == 1645


def test_dual_scores_are_independent_of_batch():
    rng = np.random.default_rng(42)
    a, b = [rng.uniform(0.1, 0.5, (12, k, k)).astype("f") for k in (16, 8)]
    for cat in ["bottle", "grid"]:
        *params, limit = fit(a[:9], b[:9], cat)
        assert len(params[-1]) == (2 if cat in TEXTURES else 0)
        assert np.isfinite(limit) and limit > 0
        np.testing.assert_allclose(
            combine(a[9:], b[9:], *params)[:1], combine(a[9:10], b[9:10], *params)
        )


def test_production_timing_pairs():
    cases = read("production")
    expected = {(x["product"], x["path"]): x for x in read("relative")}
    profiles = {
        k: {(x["product"], x["path"]): x for x in cases if x["run"] == k}
        for k in ("cuda16", "cuda32", "cpu32")
    }
    assert len(cases) == 225
    ids = profiles["cuda16"].keys()
    assert all(keys.keys() == ids for keys in profiles.values())
    assert len(ids) == 75 and set(ids) <= expected.keys()
    for product in {c for c, _ in expected}:
        assert sum(c == product for c, _ in ids) == 5
    for row in cases:
        assert 0 < float(row["model_ms"]) < float(row["file_ms"])
        ref = expected[row["product"], row["path"]]
        assert float(row["threshold"]) == float(ref["threshold"])
        assert int(row["reject"]) == (float(row["score"]) > float(row["threshold"]))
        if row["run"] == "cuda16":
            assert row["reject"] == ref["reject"]
