import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

from quality.discovery import discover

ROOT = Path("benchmarks/stream")


def test_hidden_names_and_count():
    rng = np.random.default_rng(123)
    for n in (3, 7):
        labels = rng.permutation(np.repeat(np.arange(n), 24))
        x = np.eye(n)[labels] + rng.normal(0, 0.02, (len(labels), n))
        assert adjusted_rand_score(labels, discover(x)) == 1


def test_ungrouped_reference_results():
    for base, expected in [(ROOT, 15), (ROOT / "fixed", 18)]:
        groups = defaultdict(set)
        with (base / "groups.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            assert row["path"].startswith("train/good/")
            groups[row["bank"]].add(row["category"])
        assert len({(r["category"], r["path"]) for r in rows}) == 2900
        assert len(groups) == expected
        assert all(len(names) == 1 for names in groups.values())
        with (base / "predictions.csv").open() as f:
            cases = list(csv.DictReader(f))
        assert len(cases) == 1725 * 16
        assert sum(r["truth"] == "new" for r in cases) == 1725
        for r in cases:
            assert r["hidden"] != r["nearest"]
            assert (r["truth"] == "new") == (r["category"] == r["hidden"])
            assert r["path"].startswith("test/")
            assert r["decision"] == (
                "new"
                if float(r["novelty"]) > 1
                else "defect"
                if float(r["local"]) > 1
                else "good"
            )
