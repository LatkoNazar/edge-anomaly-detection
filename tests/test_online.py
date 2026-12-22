import csv
from pathlib import Path

import numpy as np
import pytest

from quality.incremental import LinkedBanks


def test_stream_promote_merge_and_grow():
    m = LinkedBanks(1, 2)
    a = np.array([1.0, -0.25])
    b = np.array([1.0, 0.25])
    m.add(a, 12)
    m.add(b, 13)
    assert len(m.banks) == 2 and not m.active()
    m.add(np.array([1.0, 0.0]), 14)
    assert m.active()[0].tolist() == [12, 13, 14]
    assert m.events == [(3, 0)]
    m.add(b, 15)
    assert m.assignment[:4].tolist() == [0] * 4
    assert len(m.events) == 1
    with pytest.raises(ValueError):
        m.add(np.zeros(2), 16)
    assert m.count == 4


def test_paired_results():
    base = Path("benchmarks/online")
    with (base / "folds.csv").open() as f:
        stats = {r["hidden"]: r for r in csv.DictReader(f)}
    with (base / "predictions.csv").open() as f:
        pred = list(csv.DictReader(f))
    assert len(stats) == 16
    assert (
        len(pred)
        == len({(r["hidden"], r["category"], r["path"]) for r in pred})
        == 1725 * 16
    )
    for r in pred:
        assert r["nearest"] != r["hidden"]
        assert (r["truth"] == "new") == (r["hidden"] == r["category"])
        assert (r["decision"] == "new") == (
            float(r["angular"]) > 1 and float(r["patch"]) > 1
        )
        assert (r["decision"] == "defect") == (
            float(r["novelty"]) <= 1 and float(r["local"]) > 1
        )
        assert (r["change"] in ["kept", "fixed"]) == (r["decision"] == r["truth"])
        assert (r["change"] in ["fixed", "unresolved"]) == (r["previous"] != r["truth"])
    for hide, stat in stats.items():
        fold = [r for r in pred if r["hidden"] == hide]
        assert len(fold) == 1725
        assert np.isclose(
            np.mean([r["truth"] == r["decision"] for r in fold]),
            float(stat["accuracy"]),
        )
        assert sum(r["truth"] == "new" and r["decision"] == "new" for r in fold) == int(
            stat["new_found"]
        )


def test_all_known_audit_counts():
    base = Path("benchmarks/online")
    with (base / "paired.csv").open() as f:
        paired = list(csv.DictReader(f))
    assert len(paired) == 16
    total = paired[0]
    for k in total:
        if k != "category":
            assert int(total[k]) == sum(int(row[k]) for row in paired[1:])
    assert int(total["previous_errors"]) == 251
    assert int(total["n"]) == 1725
    assert int(total["current_errors"]) == int(total["unresolved"]) + int(
        total["regressed"]
    )
    with (base / "membership.csv").open() as f:
        enrolled = list(csv.DictReader(f))
    assert len(enrolled) == 2900
    assert all(r["path"].startswith("train/good/") for r in enrolled)
    assert len({(r["bank"], r["category"]) for r in enrolled}) == 15


def test_proxy_tradeoff():
    with Path("benchmarks/online/proxy.csv").open() as f:
        folds = list(csv.DictReader(f))
    assert len(folds) == 16
    assert sum(int(r["new_found"]) for r in folds) == 1497
    assert sum(int(r["new_as_defect"]) for r in folds) == 228
    assert all(int(r["new_pass"]) == 0 for r in folds)


def test_damage_is_a_reject_only_reclassification():
    with Path("benchmarks/online/damage_folds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16 * 4
    assert sum(int(r["found"]) for r in rows if r["method"] == "anchored") == 1715
    with Path("benchmarks/online/damage_alerts.csv").open() as f:
        alerts = list(csv.DictReader(f))
    assert (
        sum(r["hidden"] == "none" and r["anchored"] == "defect" for r in alerts) == 22
    )
    for r in alerts:
        assert r["original"] == "new"
        assert r["anchored"] in ("new", "defect")
        assert (r["anchored"] == "defect") == (
            float(r["ratio"]) < 0.5
            and float(r["local"]) > 1
            and float(r["intact"]) >= 0.25
        )
