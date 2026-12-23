"""Paired descriptive analysis against the previous compact CUDA profile."""

import csv
from pathlib import Path

import numpy as np

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.vit_eval import DEST, NEW


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def index(rows):
    result = {(r["product"], r["path"]): r for r in rows}
    assert len(result) == len(rows) == 1725
    return result


def size(cat, profile):
    d = OUT / cat
    files = [OUT / "vit-int8.pt", d / "vit.pt", d / f"vit_{profile}.npz"]
    if "detail" in NEW[profile]:
        files.extend([d / "detail.pt", d / "context.pt"])
    return sum(p.stat().st_size for p in files)


def main():
    raw = read(DEST / "decisions.csv")
    base = index(read(Path("benchmarks/edge/relative.csv")))
    paired = []
    for k in NEW:
        other = index([r for r in raw if r["profile"] == k])
        assert base.keys() == other.keys()
        for cat in CATS + ["all"]:
            keys = [i for i in base if cat == "all" or cat == i[0]]
            y, a, b = np.array(
                [
                    [int(r[i][v]) for i in keys]
                    for r, v in [(base, "defect"), (base, "reject"), (other, "reject")]
                ]
            )
            paired.append(
                {
                    "profile": k,
                    "product": cat,
                    "images": len(keys),
                    "base_correct": int(sum(a == y)),
                    "correct": int(sum(b == y)),
                    "misses": sum(y > b),
                    "false_rejects": sum(y < b),
                    "fixed": sum((a != y) & (b == y)),
                    "regressed": sum((a == y) & (b != y)),
                    "max_bytes": max(size(c, k) for c in CATS if cat in ("all", c)),
                }
            )
    save(DEST / "paired.csv", paired)
    for r in paired:
        if r["product"] == "all":
            print(r)


if __name__ == "__main__":
    main()
