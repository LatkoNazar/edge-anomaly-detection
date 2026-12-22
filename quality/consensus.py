"""Leave one product out. Higher scores indicate an unknown product."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from quality.cache import CATS, OUT

SOURCE = OUT / "consensus"
RESULTS = Path("benchmarks/consensus")


def metadata():
    cats, files = [], []
    for i, c in enumerate(CATS):
        data = json.loads((OUT / c / "split.json").read_text())
        paths = data["files"][data["fit"] :]
        cats.extend([i] * len(paths))
        files.extend(paths)
    return (
        np.array(cats),
        np.array(files),
        np.array([p.startswith("train/") for p in files]),
        np.array([p.startswith("test/good/") for p in files]),
    )


def calibrate(values, cats, val):
    # Independent banks: deleting a column also deletes all its calibration information.
    return np.array(
        [
            np.quantile(values[(cats == i) & val, i], 0.99)
            for i in range(values.shape[1])
        ]
    )


def route(values, scale, hidden):
    ratios = values / scale
    ratios[:, hidden] = np.inf
    return ratios.min(1), ratios.argmin(1)


def evaluate(score, route_ids, cats, good, val, h):
    unknown = (cats == h) & ~val
    bad = (cats != h) & ~val & ~good
    normal = (cats != h) & good

    def auc(u):
        idx = u | bad
        return roc_auc_score(u[idx], score[idx])

    return {
        "held_out": CATS[h],
        "unknown": int(unknown.sum()),
        "known_defects": int(bad.sum()),
        "known_good": int(normal.sum()),
        "auc": auc(unknown),
        "auc_good": auc(unknown & good),
        "auc_bad": auc(unknown & ~good),
        "recall": (score[unknown] > 1).mean(),
        "false_unknown_bad": (score[bad] > 1).mean(),
        "false_unknown_good": (score[normal] > 1).mean(),
        "route_bad": (route_ids[bad] == cats[bad]).mean()
        if route_ids is not None
        else "",
    }


def write(name, rows):
    with (RESULTS / (name + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def proxy_threshold(x, scale, cats, val, h):
    use = val & (cats != h)
    ratios = x[use] / scale
    ratios[:, h] = np.inf
    # Simulate novel products by removing their own column too.
    ratios[np.arange(len(ratios)), cats[use]] = np.inf
    return np.sqrt(max(1.0, np.quantile(ratios.min(1), 0.01)))


def run(key, summary, details):
    cats, files, val, good = metadata()
    d = np.load(SOURCE / (key + ".npy")).astype(np.float32)
    median = np.median(d, axis=2)
    methods = {"median": median, "global": np.load(SOURCE / (key + "_global.npy"))}
    if key == "coreset":
        best = d.argmin(1)
        two = np.partition(d, 1, axis=1)[:, :2].copy()
        for h in range(len(CATS)):
            pooled = np.median(np.where(best == h, two[:, 1], two[:, 0]), axis=1)
            score = pooled / np.quantile(pooled[val & (cats != h)], 0.99)
            summary.append(
                dict(
                    bank=key,
                    method="pooled_q99",
                    **evaluate(score, None, cats, good, val, h),
                )
            )
        mask = np.load(SOURCE / "mask.npy")
        methods["foreground"] = np.stack(
            [np.median(row[:, m], axis=1) for row, m in zip(d, mask)]
        )
        methods["top4"] = np.partition(d, -4, axis=2)[:, :, -4:].mean(2)
        methods["mean"] = d.mean(2)
        methods["lower_quartile"] = np.quantile(d, 0.25, axis=2)
        # Fraction of patches beyond each bank's normal patch distance cutoff.
        cut = np.array(
            [np.quantile(d[val & (cats == i), i], 0.95) for i in range(len(CATS))]
        )
        methods["unmatched"] = (d > cut[None, :, None]).mean(2)
    for name, x in methods.items():
        for mode in ["q99", "raw"] if name == "median" else ["q99"]:
            scale = calibrate(x, cats, val) if mode == "q99" else np.ones(len(CATS))
            for h in range(len(CATS)):
                score, ids = route(x, scale, h)
                result = evaluate(score, ids, cats, good, val, h)
                if mode == "q99" and name in (
                    "median",
                    "global",
                    "foreground",
                    "lower_quartile",
                ):
                    threshold = proxy_threshold(x, scale, cats, val, h)
                    summary.append(
                        dict(
                            bank=key,
                            method=name + "_proxy",
                            **evaluate(score / threshold, ids, cats, good, val, h),
                        )
                    )
                if mode == "raw":
                    for field in ["recall", "false_unknown_bad", "false_unknown_good"]:
                        result[field] = ""
                summary.append(dict(bank=key, method=name + "_" + mode, **result))
                if key == "coreset" and name == "median" and mode == "q99":
                    for j in np.flatnonzero(~val):
                        details.append(
                            {
                                "held_out": CATS[h],
                                "category": CATS[cats[j]],
                                "image": files[j],
                                "nearest": CATS[ids[j]],
                                "ratio": score[j],
                                "proxy_threshold": threshold,
                                "proxy_rejected": int(score[j] > threshold),
                                "rejected": int(score[j] > 1),
                            }
                        )
    print(key, flush=True)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary, details = [], []
    for key in ["coreset"] + [f"{k}_{s}" for s in (42, 43, 44) for k in (1, 5, "all")]:
        run(key, summary, details)
        write("folds", summary)
        if key == "coreset":
            write("predictions", details)


if __name__ == "__main__":
    main()
