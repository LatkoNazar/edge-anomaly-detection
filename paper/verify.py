"""Recompute the paper's binary decisions and pooled metrics from tracked CSVs."""

import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "edge"


def read(name):
    records = {}
    with (ROOT / f"{name}.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["product"], row["path"]
            if key in records:
                raise ValueError(f"Duplicate in {name}: {key}")
            records[key] = row
    return records


def audit():
    truth = read("relative")
    if len(truth) != 1725 or len({k[0] for k in truth}) != 15:
        raise ValueError("Unexpected test split")
    labels = {key: int(row["defect"]) for key, row in truth.items()}
    if sum(labels.values()) != 1258:
        raise ValueError("Unexpected defect count")
    decisions = {}
    print("Backend       TP   TN  FP  FN    Acc.   Prec.  Recall      F1   p50 ms")
    for name in ("replay", "live", "indexed", "cpu_live"):
        rows = read(name)
        if rows.keys() != truth.keys():
            raise ValueError(f"Different test images in {name}")
        rejected = set()
        for key, row in rows.items():
            limit = float(row["threshold"])
            bad = float(row["score"]) > limit
            if limit != float(truth[key]["threshold"]) or bad != int(row["reject"]):
                raise ValueError(f"Inconsistent threshold or decision in {name}: {key}")
            if bad:
                rejected.add(key)
        decisions[name] = rejected
        tp = sum(labels[key] for key in rejected)
        fp = len(rejected) - tp
        fn = sum(labels.values()) - tp
        tn = len(rows) - tp - fp - fn
        ms = median(float(r["model_ms"]) for r in rows.values())
        print(
            f"{name:10} {tp:5} {tn:4} {fp:3} {fn:3} {(tp+tn)/len(rows):7.2%} "
            f"{tp/(tp+fp):7.2%} {tp/(tp+fn):7.2%} {2*tp/(2*tp+fp+fn):7.2%} {ms:8.2f}"
        )
    for a, b in (("live", "replay"), ("cpu_live", "indexed"), ("indexed", "replay")):
        diff = decisions[a] ^ decisions[b]
        print(f"{a} vs {b}: {len(diff)} differences")
        for product, path in sorted(diff):
            print(f"  {product}/{path}")


if __name__ == "__main__":
    audit()
