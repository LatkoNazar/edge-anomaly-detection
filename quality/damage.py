"""Post-process only novelty alerts. No new forward pass or reference update."""

import csv

import numpy as np

from quality.incremental import LINK
from quality.online import (
    CATS,
    DEST,
    REPORT,
    descriptors,
    linked,
    records,
    save,
    stream,
)


def decide(original, local, ratio, limit):
    if original == "new" and local > 1 and ratio < limit:
        return "defect"
    return original


def ratios(x, banks, q, cal):
    d = np.stack([1 - (x[q] @ x[b].T).max(1) for b in banks], 1)
    top = np.sort(d, axis=1)[:, :3]
    # Simulate unknowns by removing the nearest bank of each normal reference.
    proxy = top[cal, 1] / np.maximum(top[cal, 2], 1e-8)
    return top, float(np.min(proxy)), d.argmin(1)


def main():
    rows = records()
    y, p, s = np.array(rows).T
    x = descriptors(rows)
    fit = stream(s == "fit")
    with (REPORT / "predictions.csv").open() as f:
        old = {(r["hidden"], r["category"], r["path"]): r for r in csv.DictReader(f)}
    maps = np.load(DEST / "maps.npz")
    signature = {}
    details = []
    stats = []
    for h in ["none", *CATS]:
        banks = linked(x, fit[y[fit] != h]).active()
        q = np.flatnonzero((s == "test") | ((s == "val") & (y != h)))
        cal = s[q] == "val"
        top, limit, routes = ratios(x, banks, q, cal)
        keys = [(tuple(b), tuple(q[cal & (routes == j)])) for j, b in enumerate(banks)]
        subset = []
        for i, (a, b, _), j in zip(q[~cal], top[~cal], routes[~cal]):
            r = old[h, y[i], p[i]]
            assert abs(a - float(r["angular"]) * LINK) < 1e-5
            ratio = float(a / max(b, 1e-8))
            args = r["decision"], float(r["local"]), ratio
            # The all-known map can be reused only for an identical routed bank.
            if h == "none":
                signature[i] = keys[j]
            source = "none" if keys[j] == signature[i] else h
            if source != "none" and f"{source}_{i}" not in maps:
                raise ValueError(
                    "Recompute map for changed bank or calibration references"
                )
            base = old[source, y[i], p[i]]
            assert (
                base["nearest"] == r["nearest"]
                and abs(float(base["local"]) - float(r["local"])) < 1e-5
            )
            fraction = (
                float(np.mean(maps[f"{source}_{i}"] <= 1))
                if r["decision"] == "new"
                else None
            )
            anchored = (
                decide(*args, 0.5)
                if fraction is not None and fraction >= 0.25
                else r["decision"]
            )
            row = {
                "hidden": h,
                "category": y[i],
                "path": p[i],
                "truth": r["truth"],
                "nearest": r["nearest"],
                "original": r["decision"],
                "local": r["local"],
                "first": a,
                "second": b,
                "ratio": ratio,
                "intact": fraction,
                "anchored": anchored,
                "calibrated": decide(*args, limit),
                "half": decide(*args, 0.5),
            }
            subset.append(row)
            if r["decision"] == "new":
                details.append(row)
        for name, cut in [
            ("original", 0),
            ("half", 0.5),
            ("calibrated", limit),
            ("anchored", 0.5),
        ]:
            truth = np.array([r["truth"] for r in subset])
            pred = np.array([r[name] for r in subset])
            stats.append(
                {
                    "hidden": h,
                    "method": name,
                    "cut": cut,
                    "accuracy": np.mean(truth == pred),
                    "missed": np.sum((truth == "defect") & (pred == "good")),
                    "bad_new": np.sum((truth == "defect") & (pred == "new")),
                    "unknown": np.sum(truth == "new"),
                    "found": np.sum((truth == "new") & (pred == "new")),
                }
            )
    save("damage_folds", stats, REPORT)
    save("damage_alerts", details, REPORT)


if __name__ == "__main__":
    main()
