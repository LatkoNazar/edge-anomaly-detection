"""Evaluate exports in isolated Linux workers, sharing decoded read-only images."""

import csv
import multiprocessing as mp
import sys
from pathlib import Path

import evaluate
from shared.images import read, split


def sweep(category):
    root = Path("data/mvtec") / category
    out = Path("benchmarks") / category
    out.mkdir(parents=True, exist_ok=True)
    _, val = split(root)
    test = sorted((root / "test").glob("*/*.png"))
    images = {p: read(p) for p in val + test}
    masks = {p: evaluate.truth(root, p) for p in test}
    evaluate.read = images.__getitem__
    evaluate.truth = lambda root, p: masks[p]
    paths = sorted((Path("artifacts") / category).glob("*.onnx"))
    assert len(paths) == 10
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pool:
        rows = pool.map(evaluate.measure, paths, chunksize=1)
    with (out / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sweep(sys.argv[1])
