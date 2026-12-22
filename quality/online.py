"""Incremental DINO memory and paired holdout audit."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from torch.nn import functional as F

from quality.cache import CATS, OUT
from quality.discovery import normalize
from quality.incremental import LINK, enroll, linked
from quality.metrics import calibrate, scores
from quality.models import smooth
from quality.stream import records, save, stream

DEST = OUT / "online"
REPORT = Path("benchmarks/online")


def descriptors(rows):
    x = np.zeros((len(rows), 768), np.float32)
    for part in ("fit", "query"):
        ids = np.array(
            [i for i, r in enumerate(rows) if (r[2] == "fit") == (part == "fit")]
        )
        for start in range(0, len(ids), 24):
            with np.load(DEST / f"{part}{start}.npz") as a:
                assert np.array_equal(a["ids"], ids[start : start + 24])
                x[a["ids"]] = a["desc"]
    return normalize(x)


def audit(x, y, s):
    data = []
    for seed in (42, 43, 44):
        order = stream(s == "fit", seed)
        for method, grid in (
            ("leader", [0.08, 0.12, 0.2]),
            ("linked", [0.025, 0.04, LINK, 0.06, 0.08, 0.1]),
        ):
            for radius in grid:
                if method == "leader":
                    model, events = enroll(x, order, radius)
                    groups = model.members
                else:
                    model = linked(x, order, radius)
                    events = model.events
                    groups = model.banks.values()
                labels = np.full(len(x), -1)
                for j, ids in enumerate(groups):
                    labels[ids] = j
                data.append(
                    {
                        "seed": seed,
                        "method": method,
                        "radius": radius,
                        "groups": len(groups),
                        "active": len(model.active()),
                        "ARI": adjusted_rand_score(y[order], labels[order]),
                        "last_confirmation": events[-1][0],
                    }
                )
    save("orders", data, REPORT)


def route(x, banks, q):
    d = np.stack([1 - (x[q] @ x[list(b)].T).max(1) for b in banks], 1)
    order = d.argsort(1)[:, :2]
    return order, np.take_along_axis(d, order, axis=1)


@torch.inference_mode()
def maps(s, q, requests):
    table = {}
    fids = np.flatnonzero(s == "fit")
    patch = np.empty((len(fids), 256, 768), np.float16)
    for i in range(0, len(fids), 24):
        a = np.load(DEST / f"fit{i}.npz")
        patch[i : i + 24] = a["patch"]
    handles = {}
    for bank, needs in requests.items():
        b = patch[np.searchsorted(fids, bank)].reshape(-1, 768)
        if len(b) > 65536:
            b = b[np.random.default_rng(42).choice(len(b), 65536, replace=False)]
        handles[bank] = torch.from_numpy(b.T.copy()).cuda()
        for i in needs:
            table.setdefault(i, []).append(bank)
    out = {}
    for start in range(0, len(q), 24):
        a = np.load(DEST / f"query{start}.npz")
        batch = torch.from_numpy(a["patch"]).cuda()
        for j, i in enumerate(a["ids"]):
            for b in table.get(i, []):
                dist = 2 - (batch[j] @ handles[b]).amax(1).float()
                m = F.interpolate(
                    smooth(dist.view(1, 1, 40, 40)),
                    size=32,
                    mode="bilinear",
                    align_corners=False,
                )
                out[i, b] = (float(dist.median()), m[0, 0].cpu().numpy())
        if start % 240 == 0:
            print("retrieved", start, flush=True)
    return out


def evaluate(banks, q, cal, order, dists, lookup):
    raw = np.stack([lookup[i, banks[j]][1] for i, j in zip(q, order[:, 0])])
    med = np.array([lookup[i, banks[j]][0] for i, j in zip(q, order[:, 0])])
    scale = []
    for j in range(len(banks)):
        chosen = order[:, 0] == j
        ref = chosen & cal
        if not ref.any():
            raise ValueError("No calibration data for bank")
        w, limit = calibrate(raw[ref], int(ref.sum()))
        raw[chosen] *= w / limit
        scale.append(np.quantile(med[ref], 0.99))
    scale = np.array(scale)
    proxy = np.array(
        [lookup[i, banks[j]][0] / scale[j] for i, j in zip(q[cal], order[cal, 1])]
    )
    patch = med / scale[order[:, 0]] / np.sqrt(max(1.0, np.quantile(proxy, 0.01)))
    angular = dists[:, 0] / LINK
    novelty = np.minimum(patch, angular)
    return angular, patch, novelty, scores(raw), raw


def main():
    REPORT.mkdir(exist_ok=True)
    rows = records()
    y, p, s = np.array(rows).T
    x = descriptors(rows)
    audit(x, y, s)
    fit = stream(s == "fit")
    query = np.flatnonzero(s != "fit")
    folds = {}
    requests = defaultdict(set)
    for hide in ["none", *CATS]:
        model = linked(x, fit[y[fit] != hide])
        banks = [tuple(b) for b in model.active()]
        q = query[stream((s[query] == "test") | (y[query] != hide))]
        cal = s[q] == "val"
        order, d = route(x, banks, q)
        for i, pair in zip(q, order):
            requests[banks[pair[0]]].add(i)
            if s[i] == "val":
                requests[banks[pair[1]]].add(i)
        folds[hide] = banks, q, cal, order, d
        if hide == "none":
            save(
                "events",
                [{"step": step, "bank": j} for step, j in model.events],
                REPORT,
            )
            save(
                "membership",
                [
                    {"step": k + 1, "bank": j, "category": y[i], "path": p[i]}
                    for k, (i, j) in enumerate(zip(fit, model.assignment))
                ],
                REPORT,
            )
    print("banks", len(requests), flush=True)
    lookup = maps(s, query, requests)
    with (Path("benchmarks/stream") / "predictions.csv").open() as file:
        old = {(r["hidden"], r["category"], r["path"]): r for r in csv.DictReader(file)}
    results = []
    stats = []
    gallery = {}
    for hide, (banks, q, cal, order, d) in folds.items():
        angle, patch, nov, local, raw = evaluate(banks, q, cal, order, d, lookup)
        pred = np.where(nov > 1, "new", np.where(local > 1, "defect", "good"))
        names = []
        for b in banks:
            cats, n = np.unique(y[list(b)], return_counts=True)
            names.append(cats[n.argmax()])
        truth = np.where(
            y[q] == hide,
            "new",
            np.where(np.char.startswith(p[q], "test/good/"), "good", "defect"),
        )
        t = ~cal
        known = t & (truth != "new")
        novel = t & ~known
        bad = t & (truth == "defect")
        good = t & (truth == "good")
        for j in np.flatnonzero(t):
            i = q[j]
            prev = old[hide, y[i], p[i]]
            assert truth[j] == prev["truth"]
            tag = (
                ("kept" if pred[j] == truth[j] else "regressed")
                if prev["decision"] == truth[j]
                else ("fixed" if pred[j] == truth[j] else "unresolved")
            )
            results.append(
                {
                    "hidden": hide,
                    "category": y[i],
                    "path": p[i],
                    "truth": truth[j],
                    "previous": prev["decision"],
                    "decision": pred[j],
                    "change": tag,
                    "nearest": names[order[j, 0]],
                    "angular": angle[j],
                    "patch": patch[j],
                    "novelty": nov[j],
                    "local": local[j],
                }
            )
            if hide == "none" or novel[j]:
                gallery[f"{hide}_{i}"] = raw[j]
        stat = {
            "hidden": hide,
            "banks": len(banks),
            "route": (np.array(names)[order[known, 0]] == y[q[known]]).mean(),
            "accuracy": (pred[t] == truth[t]).mean(),
            "new_count": novel.sum(),
            "new_found": (pred[novel] == "new").sum(),
            "bad_new": (pred[bad] == "new").sum(),
            "bad_pass": (pred[bad] == "good").sum(),
            "bad_detect": (pred[bad] == "defect").sum(),
            "good_new": (pred[good] == "new").sum(),
            "good_reject": (pred[good] == "defect").sum(),
            "good_pass": (pred[good] == "good").sum(),
            "patch_only_bad_new": (patch[bad] > 1).sum(),
            "angle_only_bad_new": (angle[bad] > 1).sum(),
            "auc": roc_auc_score(novel[novel | bad], nov[novel | bad])
            if novel.any()
            else "",
        }
        print(stat, flush=True)
        stats.append(stat)
    save("folds", stats, REPORT)
    save("predictions", results, REPORT)
    np.savez(DEST / "maps.npz", **gallery)


if __name__ == "__main__":
    main()
