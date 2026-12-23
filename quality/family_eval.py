"""Evaluate transfer from controlled synthetic examples to real defect families."""

import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.edge import DEST, engine, pack
from quality.families import FAMILY, LABELS, MODEL, prepare
from quality.metrics import scores
from quality.models import inputs


def main():
    torch.set_num_threads(1)
    head = engine(MODEL, 1)
    rows = []
    for cat in CATS:
        d = OUT / cat
        pack(d / "patchcore_int8.onnx", d / "edge.onnx")
        info = json.loads((d / "split.json").read_text())
        start = info["fit"] + info["val"]
        rgb = np.load(d / "rgb.npy", mmap_mode="r")[start:]
        a = np.load(d / "edge.npz")
        maps = a["maps"][info["val"] :]
        pred = scores(maps * a["weights"]) > a["limit"]
        for p, x, m, bad in zip(info["files"][start:], rgb, maps, pred):
            t = time.perf_counter()
            z = prepare(inputs(x[None]), torch.from_numpy(m[None, None])).numpy()
            v = head.run(None, {"image": z})[0][0]
            ms = 1000 * (time.perf_counter() - t)
            kind = p.split("/")[1]
            target = (
                LABELS[FAMILY[kind]]
                if kind in FAMILY
                else "good"
                if kind == "good"
                else "unmapped"
            )
            guess = LABELS[v.argmax()]
            rows.append(
                {
                    "product": cat,
                    "path": p,
                    "truth": target,
                    "family": guess,
                    "prob": float(v.max()),
                    "pipeline": guess if bad else "good",
                    "ms": round(ms, 5),
                }
            )
    save(DEST / "families.csv", rows)
    stats = []
    for group in ["bottle", *LABELS, "mapped", "joint"]:
        subset = [
            r
            for r in rows
            if (group == "joint" and r["truth"] != "unmapped")
            or (group == "mapped" and r["truth"] in LABELS)
            or (group == "bottle" and r["product"] == "bottle")
            or r["truth"] == group
        ]
        y = [r["truth"] for r in subset]
        z = [
            r["pipeline" if group in ("joint", "bottle") else "family"] for r in subset
        ]
        stats.append(
            {
                "group": group,
                "n": len(y),
                "accuracy": np.mean(np.array(y) == z),
                "macro_f1": f1_score(y, z, average="macro")
                if group in ("joint", "mapped")
                else "",
            }
        )
    save(DEST / "family_metrics.csv", stats)
    print(stats)


if __name__ == "__main__":
    main()
