import csv
from pathlib import Path

import numpy as np
import pytest

from demo.app import app


def rows(name):
    with (Path("benchmarks/edge") / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_edge_reports():
    predictions = rows("decisions")
    keys = set()
    for summary in rows("runs"):
        group = [r for r in predictions if r["run"] == summary["run"]]
        ids = {(r["product"], r["path"]) for r in group}
        assert len(group) == len(ids) == 1725
        assert not keys or keys == ids
        keys = ids
        assert len({c for c, _ in ids}) == 15
        for r in group:
            assert int(r["reject"]) == (float(r["score"]) > float(r["threshold"]))
            assert int(r["defect"]) == ("/good/" not in r["path"])
        assert np.mean([r["reject"] == r["defect"] for r in group]) == pytest.approx(
            float(summary["accuracy"])
        )
        assert np.median([float(r["ms"]) for r in group]) == pytest.approx(
            float(summary["p50"])
        )
    assert {(r["product"], r["path"]) for r in rows("small")} == keys
    decisions = {
        (r["product"], r["path"]): r["reject"]
        for r in predictions
        if r["run"] == "edge"
    }
    families = rows("families")
    assert len(families) == 1725
    for r in families:
        assert (r["pipeline"] != "good") == bool(
            int(decisions[r["product"], r["path"]])
        )


def test_station_input(monkeypatch):
    monkeypatch.delenv("STATION_CUDA", raising=False)
    client = app.test_client()
    assert client.post("/station/run/bottle/cpu", data=b"short").status_code == 400
    x = np.full((3, 256, 256), np.nan, dtype="<f4")

    def submit(route):
        return client.post(
            "/station/run/" + route,
            data=x.tobytes(),
            content_type="application/octet-stream",
        ).status_code

    assert submit("bottle/cpu") == 400
    x.fill(0)
    assert submit("bottle/cuda") == 404
    assert submit("unknown/cpu") == 404
