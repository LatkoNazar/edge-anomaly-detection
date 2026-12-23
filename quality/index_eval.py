"""CPU replay using the frozen release and its original thresholds."""

import csv
from pathlib import Path

import numpy as np
import torch

from benchmark_report import save
from quality.cache import CATS, ROOT
from quality.inspect import Inspector


def main():
    torch.set_num_threads(6)
    d = Path("benchmarks/edge")
    with (d / "relative.csv").open() as f:
        rows = list(csv.DictReader(f))
    results = []
    for c in CATS:
        engine = Inspector(c, device="cpu")
        tests = [r for r in rows if r["product"] == c]
        for _ in range(5):
            engine.predict(ROOT / c / tests[0]["path"])
        for r in tests:
            v = engine.predict(ROOT / c / r["path"])
            results.append(
                {"product": c, "path": r["path"], "defect": int(r["defect"]), **v}
            )
        a = results[-len(tests) :]
        print(
            c,
            np.percentile([x["model_ms"] for x in a], [50, 95, 100]),
            sum(int(r["reject"]) != x["reject"] for r, x in zip(tests, a)),
            sum(x["defect"] != x["reject"] for x in results),
            flush=True,
        )
    save(d / "indexed.tmp", results)
    (d / "indexed.tmp").replace(d / "indexed.csv")


if __name__ == "__main__":
    main()
