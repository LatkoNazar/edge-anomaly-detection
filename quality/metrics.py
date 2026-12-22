"""Derive calibration from held-out normals before opening test ground truth."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from benchmark_report import save
from evaluate import aupro, truth
from quality.cache import CATS, OUT, ROOT

RESULT = Path("benchmarks/quality")
NAMES = ["patchcore", "student_teacher", "efficientad"]


def scores(maps):
    return np.partition(maps.reshape(len(maps), -1), -4, axis=1)[:, -4:].mean(1)


def calibrate(maps, n):
    ref = maps[:n]
    prior = ref.mean(0)
    weights = np.sqrt(2 * prior.mean() / np.maximum(1e-8, prior.mean() + prior))
    threshold = float(np.quantile(scores(ref * weights), 0.95))
    return weights, threshold


def measure(cat, tag, truths):
    d = OUT / cat
    info = json.loads((d / "split.json").read_text())
    n = info["val"]
    a = np.load(d / (tag + ".npz"))
    maps = a["maps"]
    ms = a["ms"][n:]
    assert np.isfinite(maps).all()
    w, limit = calibrate(maps, n)
    maps = maps[n:] * w
    values = scores(maps)
    paths = info["files"][info["fit"] + n :]
    labels = np.array(["/good/" not in p for p in paths])
    decisions = values > limit
    order = sorted(zip(paths, values, labels, ms, decisions))
    rows = [
        {"path": p, "score": float(s), "defect": int(y), "ms": t, "reject": int(b)}
        for p, s, y, t, b in order
    ]
    save(RESULT / cat / (tag + ".csv"), rows)
    row = {
        "category": cat,
        "model": tag,
        "n": len(labels),
        "threshold": limit,
        "image_auc": roc_auc_score(labels, values),
        "accuracy": accuracy_score(labels, decisions),
        "precision": precision_score(labels, decisions, zero_division=0),
        "recall": recall_score(labels, decisions),
        "f1": f1_score(labels, decisions),
        "misses": int(sum(labels & ~decisions)),
        "false_rejects": int(sum(~labels & decisions)),
        "p50": np.median(ms),
        "p95": np.percentile(ms, 95),
    }
    if tag.endswith("_gpu") and not tag.startswith(("dino", "large")):
        path = RESULT / cat / (tag[:-3] + "fp32.csv")
        if path.exists():
            from benchmark_report import records

            row["delta"] = max(
                abs(r["score"] - float(old["score"]))
                for r, old in zip(rows, records(path))
            )
    else:
        grid = np.stack(
            [
                np.asarray(
                    Image.fromarray(m).resize((96, 96), Image.Resampling.BILINEAR)
                )
                for m in maps
            ]
        )
        row.update(
            pixel_auc=roc_auc_score(truths.ravel(), grid.ravel()),
            aupro=aupro(truths, grid),
        )
    return row


def main(kind):

    RESULT.mkdir(exist_ok=True)
    allrows = []
    for cat in CATS:
        d = OUT / cat
        (RESULT / cat).mkdir(exist_ok=True)
        info = json.loads((d / "split.json").read_text())
        paths = info["files"][info["fit"] + info["val"] :]
        masks = np.stack([truth(ROOT / cat, Path(p)) for p in paths])
        tags = (
            [name + "_" + mode for name in NAMES for mode in ["fp32", "int8"]]
            if kind == "cpu"
            else [name + "_gpu" for name in NAMES]
            if kind == "gpu"
            else [kind + "_gpu"]
        )
        for tag in tags:
            row = measure(cat, tag, masks)
            print(
                cat,
                tag,
                round(row["image_auc"], 3),
                round(row["accuracy"], 3),
                flush=True,
            )
            allrows.append(row)
    save(RESULT / (kind + ".csv"), allrows)


if __name__ == "__main__":
    main(sys.argv[1])
