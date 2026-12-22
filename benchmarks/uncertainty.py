"""Paired stratified bootstrap of bottle image AUROC differences."""

import csv
from pathlib import Path

import numpy as np


def scores(name):
    rows = sorted(
        csv.DictReader((Path(__file__).parent / "bottle" / (name + ".csv")).open()),
        key=lambda r: r["path"],
    )
    return (
        np.array([float(r["score"]) for r in rows]),
        [r["path"] for r in rows],
        np.array([int(r["defect"]) for r in rows]),
    )


def bootstrap(a, b):
    x, paths, y = scores(a)
    z, other, labels = scores(b)
    assert paths == other and np.array_equal(y, labels)
    rng = np.random.default_rng(42)
    pos, neg = [
        rng.choice(np.flatnonzero(y == c), (5000, int((y == c).sum()))) for c in (1, 0)
    ]

    def auc(v):
        diff = v[pos][:, :, None] - v[neg][:, None, :]
        return (np.sign(diff).mean((1, 2)) + 1) / 2

    return np.quantile(auc(x) - auc(z), [0.025, 0.975])


if __name__ == "__main__":
    for a, b in [
        ("student_teacher", "patchcore"),
        ("patchcore_int8", "patchcore"),
        ("efficientad_int8", "efficientad"),
    ]:
        print(a, b, bootstrap(a, b))
