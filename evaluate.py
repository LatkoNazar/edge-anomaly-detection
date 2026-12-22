import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

from shared.images import SIZE, read, split
from shared.runtime import predict, session


def aupro(masks, maps, limit=0.3):
    weights = np.ones(masks.shape)
    for m, w in zip(masks, weights):
        ids, n = label(m, np.ones((3, 3)))
        if n:
            w[m] = 1 / np.bincount(ids.ravel())[ids[m]]
    fpr, pro, _ = roc_curve(masks.ravel(), maps.ravel(), sample_weight=weights.ravel())
    keep = fpr < limit
    return (
        np.trapezoid(
            np.r_[pro[keep], np.interp(limit, fpr, pro)], np.r_[fpr[keep], limit]
        )
        / limit
    )


def truth(root, p):
    if p.parent.name == "good":
        return np.zeros((SIZE, SIZE), bool)
    with Image.open(
        root / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
    ) as im:
        return (
            np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))
            > 0
        )


def measure(path):
    root = Path("data/mvtec") / path.parent.name
    _, valid = split(root)
    test = sorted((root / "test").glob("*/*.png"))
    model = session(path)
    val = np.stack([predict(model, read(p)) for p in valid])
    threshold = float(np.quantile(val.max((1, 2)), 0.95))
    maps = []
    ms = []
    for p in test:
        x = read(p)
        start = time.perf_counter()
        maps.append(predict(model, x))
        ms.append((time.perf_counter() - start) * 1000)
    maps = np.stack(maps)
    scores = maps.max((1, 2))
    y = np.array([p.parent.name != "good" for p in test])
    masks = np.stack([truth(root, p) for p in test])
    row = {
        "model": path.stem,
        "image_auc": roc_auc_score(y, scores),
        "pixel_auc": roc_auc_score(masks.ravel(), maps.ravel()),
        "aupro": aupro(masks, maps),
        "f1": f1_score(y, scores > threshold),
        "threshold": threshold,
        "p50_ms": np.median(ms),
        "p95_ms": np.percentile(ms, 95),
        "fps": 1000 / np.mean(ms),
        "size_mib": path.stat().st_size / 2**20,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    with open(path.with_suffix(".json"), "w") as f:
        json.dump({"threshold": threshold}, f)
    with open(Path("benchmarks") / path.parent.name / (path.stem + ".csv"), "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["path", "defect", "score", "latency_ms"])
        writer.writerows(
            (str(p.relative_to(root)), int(a), b, c)
            for p, a, b, c in zip(test, y, scores, ms)
        )
    return {k: round(float(v), 6) if k != "model" else v for k, v in row.items()}


def evaluate(category):
    out = Path("benchmarks") / category
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted((Path("artifacts") / category).glob("*.onnx")):
        result = subprocess.check_output(
            [sys.executable, __file__, "--one", str(path)], text=True
        )
        print(result, flush=True)
        rows.append(json.loads(result))
    with open(out / "summary.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if "--one" in sys.argv:
        print(json.dumps(measure(Path(sys.argv[2]))))
    else:
        evaluate(sys.argv[1] if len(sys.argv) > 1 else "bottle")
