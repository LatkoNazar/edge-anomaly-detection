"""Evaluate automatic reference groups and three-way decisions."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

from quality.cache import CATS
from quality.discovery import discover, normalize
from quality.stream_banks import groups, key, stream
from quality.stream_cache import DIR, records

REPORT = Path("benchmarks/stream")


def save(name, rows, directory):
    with (directory / (name + ".csv")).open("w") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score_maps(raw):
    smooth = uniform_filter(raw.astype(np.float32), size=(1, 3, 3), mode="nearest")
    return smooth


def local_score(m):
    return np.partition(m.reshape(len(m), -1), -4, axis=1)[:, -4:].mean(1)


def infer(x, banks, query, cal, source):
    centers = normalize(np.stack([x[b].mean(0) for b in banks]))
    assigned = (normalize(x[query[cal]]) @ centers.T).argmax(1)
    glob = []
    loc = []
    weights = []
    for j, b in enumerate(banks):
        d = np.load(DIR / (key(b) + ".npy"), mmap_mode="r")
        raw = d[source].astype(np.float32)
        median = np.median(raw, axis=(1, 2))
        ref = cal[assigned == j]
        if not len(ref):
            raise ValueError("Uncalibrated component")
        glob.append(median / np.quantile(median[ref], 0.99))
        smooth = score_maps(raw)
        prior = smooth[ref].mean(0)
        w = np.sqrt(2 * prior.mean() / np.maximum(1e-8, prior + prior.mean()))
        w = w / np.quantile(local_score(smooth[ref] * w), 0.95)
        loc.append(local_score(smooth * w))
        weights.append(w)
    ratios = np.stack(glob, axis=1)
    proxies = ratios[cal].copy()
    proxies[np.arange(len(cal)), assigned] = np.inf
    threshold = np.sqrt(max(1.0, np.quantile(proxies.min(1), 0.01)))
    ids = ratios.argmin(1)
    return (
        ids,
        ratios.min(1) / threshold,
        np.stack(loc, axis=1)[np.arange(len(ids)), ids],
        weights,
    )


def main(k=None):
    directory = REPORT if k is None else REPORT / "fixed"
    directory.mkdir(parents=True, exist_ok=True)
    y, paths, s = np.array(records()).T
    x = np.load(DIR / "global.npy")
    train = stream(s == "fit")
    q = np.flatnonzero(s != "fit")
    curve = []
    for seed in (42, 43, 44):
        for n in (128, 256, 512, 1024, 2048, len(train)):
            ids = stream(s == "fit", seed)[:n]
            labels = discover(x[ids], k)
            curve.append(
                {
                    "seed": seed,
                    "n": n,
                    "groups": len(set(labels)),
                    "actual": len(set(y[ids])),
                    "ARI": adjusted_rand_score(y[ids], labels),
                    "NMI": normalized_mutual_info_score(y[ids], labels),
                }
            )
    save("growth", curve, directory)
    rows = []
    stats = []
    for hide in ["none", *CATS]:
        banks = groups(x, train[y[train] != hide], k)
        source = stream((s[q] == "test") | (y[q] != hide))
        query = q[source]
        cal = np.flatnonzero(s[query] == "val")
        ids, nov, local, w = infer(x, banks, query, cal, source)
        np.save(
            DIR / (hide + ("_weights.npy" if k is None else "_fixed_weights.npy")), w
        )
        pred = np.where(nov > 1, "new", np.where(local > 1, "defect", "good"))
        # Product names enter only after decisions.
        names = []
        membership = []
        for j, b in enumerate(banks):
            labels, cnt = np.unique(y[b], return_counts=True)
            names.append(labels[cnt.argmax()])
            membership.extend(
                {"bank": j, "category": c, "path": p} for c, p in zip(y[b], paths[b])
            )
        if hide == "none":
            save("groups", membership, directory)
        known = y[query] != hide
        ok = np.char.startswith(paths[query], "test/good/")
        truth = np.where(~known, "new", np.where(ok, "good", "defect"))
        t = s[query] == "test"
        u = t & ~known
        bad = t & known & ~ok
        good = t & known & ok
        for i in np.flatnonzero(t):
            rows.append(
                {
                    "hidden": hide,
                    "category": y[query[i]],
                    "path": paths[query[i]],
                    "bank": ids[i],
                    "nearest": names[ids[i]],
                    "novelty": round(float(nov[i]), 7),
                    "local": round(float(local[i]), 7),
                    "truth": truth[i],
                    "decision": pred[i],
                }
            )
        r = {
            "hidden": hide,
            "banks": len(banks),
            "accuracy": (pred[t] == truth[t]).mean(),
            "route": (np.array(names)[ids[t & known]] == y[query[t & known]]).mean(),
            "new_count": int(u.sum()),
            "new_found": int((pred[u] == "new").sum()),
            "bad_new": int((pred[bad] == "new").sum()),
            "bad_pass": int((pred[bad] == "good").sum()),
            "bad_detect": int((pred[bad] == "defect").sum()),
            "good_new": int((pred[good] == "new").sum()),
            "good_reject": int((pred[good] == "defect").sum()),
            "good_pass": int((pred[good] == "good").sum()),
            "auc": roc_auc_score(u[u | bad], nov[u | bad]) if u.any() else "",
        }
        print(r, flush=True)
        stats.append(r)
    save("folds", stats, directory)
    save("predictions", rows, directory)


if __name__ == "__main__":
    import sys

    main(10 if "--fixed" in sys.argv else None)
