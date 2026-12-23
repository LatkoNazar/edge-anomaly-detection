"""Paired execution benchmark on five evenly spaced test files per product."""

import csv
from pathlib import Path

import numpy as np
import torch

from benchmark_report import save
from quality.cache import CATS, ROOT
from quality.inspect import Inspector


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dest = Path("benchmarks/edge")
    with (dest / "relative.csv").open() as f:
        cases = list(csv.DictReader(f))
    rows = []
    for i, cat in enumerate(CATS):
        items = [r for r in cases if r["product"] == cat]
        sample = [items[k] for k in np.linspace(0, len(items) - 1, 5, dtype=int)]
        torch.set_num_threads(2)
        engines = {
            name: Inspector(cat, fp32=name == "cuda32") for name in ("cuda32", "cuda16")
        }
        for engine in engines.values():
            for _ in range(5):
                engine.predict(ROOT / cat / sample[0]["path"])
        for j, r in enumerate(sample):
            for name in list(engines)[:: (-1 if (i + j) % 2 else 1)]:
                rows.append(
                    {
                        "product": cat,
                        "path": r["path"],
                        "run": name,
                        **engines[name].predict(ROOT / cat / r["path"]),
                    }
                )
        del engines
        torch.set_num_threads(6)
        cpu = Inspector(cat, device="cpu", indexed=False)
        for _ in range(2):
            cpu.predict(ROOT / cat / sample[0]["path"])
        for r in sample:
            rows.append(
                {
                    "product": cat,
                    "path": r["path"],
                    "run": "cpu32",
                    **cpu.predict(ROOT / cat / r["path"]),
                }
            )
        for key in ("cuda32", "cuda16", "cpu32"):
            v = [r["model_ms"] for r in rows if r["run"] == key]
            print(cat, key, np.percentile(v, [50, 95, 100]), flush=True)
    save(dest / "production.csv", rows)


if __name__ == "__main__":
    main()
