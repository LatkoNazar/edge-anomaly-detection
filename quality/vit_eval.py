"""Fixed p95 protocols for existing DINO maps and compressed two-view runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.dual import TEXTURES, filtered
from quality.metrics import calibrate, scores

DEST = Path("benchmarks/vit")
# The first two maps have already been smoothed by DINOv2. For pooled
# experiments use the same cross-fitting rule for all views.
BASE = {
    "448": ("448",),
    "560": ("560",),
    "560_loo": ("560",),
    "pair": ("560", "448"),
    "pair_relative": ("560", "448"),
    "hybrid": ("560", "detail", "context"),
}
NEW = {
    "q448": ("q448",),
    "q_detail": ("q_detail",),
    "q_pair": ("q_detail", "q448"),
    "q_relative": ("q_detail", "q448"),
    "q_detail_relative": ("q_detail",),
    "q_detail_hybrid": ("q_detail", "detail", "context"),
    "q_hybrid": ("q_detail", "q448", "detail", "context"),
}
RELATIVE = {
    "q_detail_relative",
    "q_detail_hybrid",
    "pair_relative",
    "q_relative",
    "hybrid",
    "q_hybrid",
}


FUSION = ("q_max", "q_geometric", "q_standard", "q_median")
for profile in FUSION:
    NEW[profile] = NEW["q_hybrid"]
    RELATIVE.add(profile)


def params(m, key, relative):
    w, _ = calibrate(m, len(m))
    trim = {"context": 1, "detail": 3}.get(key, 0)
    if trim:
        w[:trim] = w[-trim:] = 0
        w[:, :trim] = w[:, -trim:] = 0
    w /= np.median(scores(m * w))
    return w, float(np.median(m)) if relative else 0.0


def predict(m, weight, base):
    v = scores(m * weight)
    if base:
        v *= base / np.maximum(np.median(m, (1, 2)), 1e-7)
    return v


def crossfit(normals, key, relative):
    y = []
    for i in range(len(normals)):
        args = params(normals[np.arange(len(normals)) != i], key, relative)
        y.append(predict(normals[i : i + 1], *args)[0])
    return np.array(y), params(normals, key, relative)


def pool(vectors, profile="q_hybrid", scale=None):
    values = np.stack(vectors)
    if profile == "q_median":
        return np.median(values, axis=0)
    if profile == "q_max":
        return values.max(axis=0)
    if profile == "q_geometric":
        return np.exp(np.log(values.clip(1e-7)).mean(axis=0))
    if profile == "q_standard":
        return (np.log(values.clip(1e-7)) / scale[:, None]).mean(axis=0)
    return np.linalg.norm(values, axis=0)


def evaluate(cat, profiles):
    d = OUT / cat
    info = json.loads((d / "split.json").read_text())
    n = info["val"]
    paths = info["files"][info["fit"] + n :]
    maps = {
        k: np.load(d / file)["maps"]
        for k, file in [
            ("448", "dino_gpu.npz"),
            ("560", "large_gpu.npz"),
            ("detail", "detail.npz"),
            ("context", "context.npz"),
        ]
    }
    for key in ["detail", "context"]:
        maps[key] = filtered(maps[key])
    if any(name in NEW for name in profiles):
        a = np.load(d / "vit.npz")
        maps.update(q_detail=a["a"], q448=a["b"])
    cache = {}
    for name, keys in profiles.items():
        bundle = {}
        if name in ("448", "560"):
            w, limit = calibrate(maps[name][:n], n)
            vals = scores(maps[name][n:] * w)
        else:
            cal = []
            test = []
            relative = cat in TEXTURES and name in RELATIVE
            for key in keys:
                if (key, relative) not in cache:
                    cache[key, relative] = crossfit(maps[key][:n], key, relative)
                y, (w, base) = cache[key, relative]
                cal.append(y)
                test.append(predict(maps[key][n:], w, base))
                bundle[key] = w
                bundle[key + "_base"] = base
            scale = None
            if name == "q_standard":
                scale = np.log(np.stack(cal).clip(1e-7)).std(axis=1).clip(1e-6)
                bundle["scale"] = scale
            limit = float(np.quantile(pool(cal, name, scale), 0.95))
            vals = pool(test, name, scale)
            np.savez(d / ("vit_" + name + ".npz"), limit=limit, **bundle)
        for p, v in zip(paths, vals, strict=True):
            yield {
                "profile": name,
                "product": cat,
                "path": p,
                "score": float(v),
                "threshold": limit,
                "defect": int("/good/" not in p),
                "reject": int(float(v) > limit),
            }


def report(rows, profiles):
    summary = []
    for name in profiles:
        group = [r for r in rows if r["profile"] == name]
        y, z = np.array([[r[k] for r in group] for k in ["defect", "reject"]])
        tp = sum(y * z)
        auc = []
        for cat in CATS:
            subset = [r for r in group if r["product"] == cat]
            auc.append(
                roc_auc_score(
                    [r["defect"] for r in subset], [r["score"] for r in subset]
                )
            )
        summary.append(
            {
                "profile": name,
                "n": len(y),
                "correct": sum(y == z),
                "accuracy": np.mean(y == z),
                "misses": sum(y * (1 - z)),
                "false_rejects": sum((1 - y) * z),
                "precision": tp / sum(z),
                "recall": tp / sum(y),
                "f1": 2 * tp / sum(y + z),
                "macro_auc": np.mean(auc),
            }
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", action="store_true")
    args = p.parse_args()
    profiles = BASE if args.base else BASE | NEW
    rows = [r for c in CATS for r in evaluate(c, profiles)]
    summary = report(rows, profiles)
    for r in summary:
        print(
            r["profile"],
            r["correct"],
            round(r["accuracy"], 5),
            r["misses"],
            r["false_rejects"],
            round(r["macro_auc"], 5),
        )
    if not args.base:
        DEST.mkdir(exist_ok=True)
        save(DEST / "decisions.csv", rows)
        save(DEST / "results.csv", summary)
