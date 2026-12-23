import csv
from itertools import product

from quality.vlm import QUESTIONS, REPORT, action, cases


def test_adviser_cannot_accept_or_enroll():
    for ident, condition in product(
        (*QUESTIONS["identity"]["criteria"], None),
        (*QUESTIONS["condition"]["criteria"], None),
    ):
        result = action(ident, condition)
        assert result in ("review", "candidate_only", "isolate_damage")
        assert (result == "candidate_only") == (
            ident == "different" and condition == "clear"
        )
        if condition == "damaged":
            assert result == "isolate_damage"


def test_decision_audit_offline():
    with (REPORT / "pilot.csv").open() as file:
        results = list(csv.DictReader(file))
    batch = cases()
    assert len(results) == len(batch) == 89
    for row, (group, source) in zip(results, batch):
        assert row["group"] == group
        assert row["path"] == source["path"]
        assert row["product"] == source["category"]
        assert row["reference"] == source["nearest"]
        assert row["action"] == action(row["identity"], row["condition"])
    assert sum(r["action"] == "candidate_only" for r in results) == 12
    assert all(
        r["group"] == "unknown_good" for r in results if r["action"] == "candidate_only"
    )
