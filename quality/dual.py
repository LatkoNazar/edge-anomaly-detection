"""Two-scale PatchCore scoring, with cross-fitted nominal calibration."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.metrics import calibrate, scores

TEXTURES = {"carpet", "leather", "wood", "tile", "grid"}


def filtered(m):
    return uniform_filter(m, (1, 3, 3), mode="nearest")


def pool(x, w):
    return scores(filtered(x) * w)


def weights(x, trim):
    w, _ = calibrate(filtered(x), len(x))
    w[:, :trim] = w[:, -trim:] = 0
    w[:trim] = w[-trim:] = 0
    return w / np.median(pool(x, w))


def context_score(b, wb, baseline):
    """Second component of the Dual norm, including texture normalization."""
    v = pool(b, wb)
    if len(baseline):
        v /= np.maximum(np.median(b, axis=(1, 2)) / baseline[1], 1e-6)
    return v


def combine(a, b, wa, wb, baseline):
    u, v = pool(a, wa), context_score(b, wb, baseline)
    if len(baseline):
        u /= np.maximum(np.median(a, axis=(1, 2)) / baseline[0], 1e-6)
    return np.hypot(u, v)


def fit_weights(a, b, cat):
    base = np.array([np.median(a), np.median(b)]) if cat in TEXTURES else np.empty(0)
    return weights(a, 3), weights(b, 1), base


def fit(a, b, cat):
    # Keep each held-out score independent of its own spatial statistics.
    normal = np.empty(len(a), np.float32)
    for i in range(len(a)):
        mask = np.arange(len(a)) != i
        params = fit_weights(a[mask], b[mask], cat)
        normal[i] = combine(a[i : i + 1], b[i : i + 1], *params)[0]
    return *fit_weights(a, b, cat), float(np.quantile(normal, 0.95))


def main():
    rows = []
    for cat in CATS:
        d = OUT / cat
        info = json.loads((d / "split.json").read_text())
        n = info["val"]
        a = np.load(d / "detail.npz")["maps"]
        b = np.load(d / "context.npz")["maps"]
        wa, wb, baseline, t = fit(a[:n], b[:n], cat)
        np.savez(d / "relative.npz", wa=wa, wb=wb, baseline=baseline, threshold=t)
        size = sum(
            (d / p).stat().st_size for p in ["detail.pt", "context.pt", "relative.npz"]
        )
        vals = combine(a[n:], b[n:], wa, wb, baseline)
        for p, s in zip(info["files"][info["fit"] + n :], vals, strict=True):
            rows.append(
                {
                    "product": cat,
                    "path": p,
                    "score": float(s),
                    "threshold": t,
                    "defect": int("/good/" not in p),
                    "reject": int(float(s) > t),
                    "bytes": size,
                }
            )
    save(Path("benchmarks/edge/relative.csv"), rows)


if __name__ == "__main__":
    main()
