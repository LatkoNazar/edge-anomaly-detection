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


def test_indexed_cpu_release():
    indexed = read("indexed")
    assert len(indexed) == 1725
    for r, ref in zip(indexed, read("relative"), strict=True):
        for key in ("product", "path", "threshold", "defect"):
            assert r[key] == ref[key]
        assert int(r["reject"]) == (float(r["score"]) > float(r["threshold"]))
        assert 0 < float(r["model_ms"]) < 200
        assert float(r["file_ms"]) >= float(r["model_ms"])
    assert sum(r["reject"] == r["defect"] for r in indexed) == 1645
    assert sum(r["reject"] == "0" and r["defect"] == "1" for r in indexed) == 40
    paired = {
        (r["product"], r["path"]): float(r["model_ms"])
        for r in read("production")
        if r["run"] == "cpu32"
    }
    fast = [
        float(r["model_ms"]) for r in indexed if (r["product"], r["path"]) in paired
    ]
    assert len(fast) == 75
    assert np.median(list(paired.values())) / np.median(fast) > 2


def test_dual_permissions_and_shape(monkeypatch):
    from demo.app import app

    post = app.test_client().post
    url = "/station/dual/bottle/"
    monkeypatch.delenv("STATION_DUAL", raising=False)
    assert post(url + "cpu").status_code == 404
    monkeypatch.setenv("STATION_DUAL", "1")
    monkeypatch.delenv("STATION_CUDA", raising=False)
    for k in ["cuda", "cuda32", "invalid"]:
        assert post(url + k).status_code == 404
    for k in ["cpu", "cpu32"]:
        assert (
            post(
                url + k, data=b"short", content_type="application/octet-stream"
            ).status_code
            == 400
        )


def test_search_covers_nondivisible_bank():
    import pytest

    torch = pytest.importorskip("torch")
    from quality.fast import Search, partition

    rng = torch.Generator().manual_seed(42)
    bank = torch.randn(16, 93, generator=rng)
    queries = torch.randn(65, 16, generator=rng)
    ids = partition(bank.T, groups=8)
    assert ids.shape == (8, 12)
    assert len(ids.unique()) == 93
    torch.testing.assert_close(
        Search(bank, ids, probes=8)(queries), (queries @ bank).amax(1)
    )


def test_dual_web_sample_agreement():
    checks = read("dual_web")
    assert len(checks) == 540
    for mode, reference in [
        ("dual_cpu", "indexed"),
        ("dual_gpu", "replay"),
        ("dual", "indexed"),
    ]:
        cases = {(r["product"], r["path"]): r for r in read(reference)}
        samples = {(r["product"], r["path"]): r for r in checks if r["mode"] == mode}
        assert len(samples) == 180
        for product in {c for c, _ in cases}:
            assert sum(c == product for c, _ in samples) == 12
        for key, row in samples.items():
            assert row["reject"] == cases[key]["reject"]
            assert abs(float(row["score"]) - float(cases[key]["score"])) < 0.001
            assert float(row["elapsed_ms"]) > 0


def test_grouped_lookup_skips_padding_and_empty_cells():
    import pytest

    torch = pytest.importorskip("torch")
    from quality.live import grouped_max

    rng = torch.Generator().manual_seed(42)
    q = torch.randn(71, 12, generator=rng)
    cells = torch.randn(9, 7, 12, generator=rng)
    centers = torch.randn(12, 9, generator=rng)
    # Only two groups receive queries in the first case. Padding must
    # never give a query a match from a different group.
    for queries, probes in [(q[:1].expand(71, 12), 2), (q, 3), (q, 9)]:
        picked = (queries @ centers).topk(probes, dim=1).indices
        expected = (queries[:, None, None, :] * cells[picked]).sum(-1).amax((1, 2))
        torch.testing.assert_close(
            grouped_max(queries, cells, centers, probes, width=8), expected
        )


def test_live_gpu_replay():
    live = read("live")
    ref = read("relative")
    assert len(live) == len(ref) == 1725
    for x, y in zip(live, ref, strict=True):
        for k in ("product", "path", "threshold"):
            assert x[k] == y[k]
        assert x["rechecked"] in ("0", "1")
        assert int(x["reject"]) == (float(x["score"]) > float(x["threshold"]))
        assert 0 < float(x["model_ms"]) < float(x["file_ms"])
    assert (
        sum(x["reject"] == y["defect"] for x, y in zip(live, ref, strict=True))
        / len(ref)
        > 0.95
    )
    assert any(x["rechecked"] == "1" for x in live)
    cases = {(r["product"], r["path"]): r for r in live}
    samples = read("live_web")
    assert len({(r["product"], r["path"]) for r in samples}) == 180
    for row in samples:
        expected = cases[row["product"], row["path"]]
        assert row["reject"] == expected["reject"]
        assert abs(float(row["score"]) - float(expected["score"])) < 0.001


def test_recorded_live_cadence():
    samples = read("live_video")
    for trial in ("live", "exhaustive"):
        rows = [r for r in samples if r["trial"] == trial]
        duration = float(rows[0]["duration_ms"])
        assert 30000 <= duration < 30100
        assert np.all(np.diff([int(r["frame"]) for r in rows]) > 0)
        assert np.all(np.diff([float(r["time_ms"]) for r in rows]) >= 0)
        assert all(0 < float(r["model_ms"]) <= float(r["elapsed_ms"]) for r in rows)
        if trial == "live":
            assert 45 <= 1000 * len(rows) / duration <= 60.1


def test_context_score_is_a_lower_bound_on_both_paths():
    from quality.dual import context_score

    rng = np.random.default_rng(42)
    detail, context = [rng.random((12, k, k), dtype=np.float32) for k in [16, 8]]
    for product in ["carpet", "bottle"]:
        wa, wb, baseline, _ = fit(detail[:9], context[:9], product)
        lower = context_score(context, wb, baseline)
        joint = combine(detail, context, wa, wb, baseline)
        assert np.all(lower <= joint)
        np.testing.assert_allclose(
            lower, combine(np.zeros_like(detail), context, wa, wb, baseline)
        )


def test_cpu_camera_replay_equivalence():
    live = read("cpu_live")
    indexed = read("indexed")
    assert len(live) == len(indexed) == 1725
    for row, ref in zip(live, indexed, strict=True):
        for key in ["product", "path", "reject", "threshold"]:
            assert row[key] == ref[key]
        assert int(row["reject"]) == (float(row["score"]) > float(row["threshold"]))
        assert row["lower_bound"] in ("0", "1")
        if row["lower_bound"] == "1":
            assert row["reject"] == "1"
            assert float(row["score"]) <= float(ref["score"]) + 1e-5
        else:
            assert abs(float(row["score"]) - float(ref["score"])) < 1e-5


def test_cpu_video_records():
    data = read("cpu_video")
    for scene in ["synthetic", "bottles"]:
        frames = [r for r in data if r["trial"] == scene]
        assert len(frames) > 0
        assert np.all(np.diff([int(r["frame"]) for r in frames]) > 0)
        assert all(r["reject"] == "1" for r in frames if r["lower_bound"] == "1")
        assert all(0 < float(r["model_ms"]) <= float(r["elapsed_ms"]) for r in frames)
