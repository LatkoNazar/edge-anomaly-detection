import csv
import json
from pathlib import Path

import numpy as np


def compare():
    check = json.loads(Path("benchmarks/browser.json").read_text())
    errors = []
    samples = check["results"]
    assert len(samples) == 360
    for item in samples:
        d = Path("benchmarks") / item["cat"]
        mode = item["mode"]
        file = d / ("web.csv" if mode == "int8" else "patchcore.csv")
        expected = next(
            float(row["score"])
            for row in csv.DictReader(file.open())
            if row["path"] == item["path"]
        )
        if mode == "int8":
            limit = json.loads((d / "web.json").read_text())["threshold"]
        else:
            limit = next(
                float(row["threshold"])
                for row in csv.DictReader((d / "summary.csv").open())
                if row["model"] == "patchcore"
            )
        errors.append(
            (
                abs(item["score"] - expected),
                item["cat"],
                item["path"],
                item["bad"] != (expected > limit),
            )
        )
    print("Largest score drift:", sorted(errors, reverse=True)[:3])
    print("Decision differences:", sum(int(r[-1]) for r in errors))
    for mode in ["fp32", "int8"]:
        print(
            mode,
            np.percentile(
                [s["ms"] for s in samples if s["mode"] == mode], [50, 95, 100]
            ),
        )
    print(check["live"])
    assert not any(r[-1] for r in errors)


if __name__ == "__main__":
    compare()
