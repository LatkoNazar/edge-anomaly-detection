import csv

import numpy as np

from quality.consensus import CATS, RESULTS, calibrate, proxy_threshold, route


def test_hidden_and_test_data_cannot_shift_threshold():
    cats = np.array([0, 1, 2, 0])
    val = np.array([True, True, True, False])
    x = np.array([[1.0, 4.0, 2.0], [4.0, 1.0, 2.0], [2.0, 2.0, 1.0], [1.0, 3.0, 1.0]])
    for rewrite in [False, True]:
        if rewrite:
            x[:, 2] = 0.01
            x[2:] = 100.0
        scale = calibrate(x, cats, val)
        assert proxy_threshold(x, scale, cats, val, 2) == 2.0
        scores, ids = route(x, scale, 2)
        assert 2 not in ids
        assert scores[0] == 1.0


def test_product_holdouts():
    with (RESULTS / "folds.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (RESULTS / "predictions.csv").open() as f:
        pred = list(csv.DictReader(f))
    assert len(pred) == 15 * 1725
    assert len({(r["held_out"], r["category"], r["image"]) for r in pred}) == len(pred)
    assert all(
        r["held_out"] != r["nearest"] and r["image"].startswith("test/") for r in pred
    )
    for key in {(r["bank"], r["method"]) for r in rows}:
        batch = [r for r in rows if (r["bank"], r["method"]) == key]
        assert sorted(r["held_out"] for r in batch) == sorted(CATS)
        assert sum(int(r["unknown"]) for r in batch) == 1725
    for r in rows:
        if r["bank"] != "coreset" or r["method"] != "median_proxy":
            continue
        fold = [x for x in pred if x["held_out"] == r["held_out"]]
        for field, subset in [
            ("recall", [x for x in fold if x["category"] == r["held_out"]]),
            (
                "false_unknown_bad",
                [
                    x
                    for x in fold
                    if x["category"] != r["held_out"]
                    and not x["image"].startswith("test/good/")
                ],
            ),
        ]:
            assert np.isclose(
                np.mean([int(x["proxy_rejected"]) for x in subset]), float(r[field])
            )
