"""Recompute scores and operating-point metrics from the saved image records."""

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark_report import records, save
from quality.metrics import RESULT


def aggregate(write=True):
    rows = defaultdict(list)
    images = {}
    for kind in ["cpu", "gpu", "dino", "large"]:
        for r in records(RESULT / (kind + ".csv")):
            rows[r["model"]].append(r)
    totals = []
    for model, group in rows.items():
        assert len({r["category"] for r in group}) == 15
        timings = []
        for r in group:
            cat = r["category"]
            items = records(RESULT / cat / (model + ".csv"))
            y = np.array([int(x["defect"]) for x in items])
            pred = np.array([int(x["reject"]) for x in items])
            scores = np.array([float(x["score"]) for x in items])
            assert len(items) == int(r["n"])
            assert abs(roc_auc_score(y, scores) - float(r["image_auc"])) < 1e-7
            assert np.array_equal(pred, scores > float(r["threshold"]))
            assert sum(pred != y) == int(r["misses"]) + int(r["false_rejects"])
            timings.extend(float(x["ms"]) for x in items)
            images[cat, model] = {x["path"]: x for x in items}
        assert len(timings) == 1725
        summary = {
            k: float(np.mean([float(r[k]) for r in group])) if k in group[0] else ""
            for k in [
                "image_auc",
                "pixel_auc",
                "aupro",
                "precision",
                "recall",
                "accuracy",
                "f1",
            ]
        }
        misses = sum(int(r["misses"]) for r in group)
        false = sum(int(r["false_rejects"]) for r in group)
        totals.append(
            dict(
                model=model,
                **summary,
                pooled=1 - (misses + false) / 1725,
                misses=misses,
                false_rejects=false,
                p50=np.median(timings),
                p95=np.percentile(timings, 95),
                maximum=max(timings),
            )
        )
    if write:
        save(RESULT / "overall.csv", totals)
    web = json.loads((RESULT / "browser.json").read_text())
    assert (
        len(web)
        == len({(r["cat"], r["kind"], r["mode"], r["path"]) for r in web})
        == 1080
    )
    diffs = []
    for sample in web:
        r = images[sample["cat"], sample["kind"] + "_" + sample["mode"]][sample["path"]]
        diffs.append(abs(float(r["score"]) - sample["score"]))
        assert int(r["reject"]) == sample["bad"], sample
    print(len(web), "browser decisions verified. Max score difference", max(diffs))
    return totals


if __name__ == "__main__":
    for row in aggregate():
        print(
            row["model"],
            *[
                round(row[k], 4)
                for k in ("image_auc", "accuracy", "pooled", "f1", "p50", "p95")
            ],
        )
