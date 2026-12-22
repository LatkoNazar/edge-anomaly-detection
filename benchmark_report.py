"""Aggregate equal-category metrics and pooled per-image observations."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def records(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize():
    root = Path("benchmarks")
    cats = sorted(p.parent for p in root.glob("*/summary.csv"))
    assert len(cats) == 15
    metrics = []
    results = []
    for model in [r["model"] for r in records(cats[0] / "summary.csv")] + ["web"]:
        latencies = []
        all_y = []
        all_pred = []
        rows = []
        for d in cats:
            row = next(
                (r for r in records(d / "summary.csv") if r["model"] == model), None
            )
            if model == "web":
                data = json.loads((d / "web.json").read_text())
                row = {"threshold": data["threshold"], "image_auc": data["auc"]}
            samples = records(d / (model + ".csv"))
            y = np.array([int(s["defect"]) for s in samples])
            pred = np.array(
                [float(s["score"]) > float(row["threshold"]) for s in samples]
            )
            times = [float(s.get("latency_ms", s.get("encoder_ms"))) for s in samples]
            all_y.extend(y)
            all_pred.extend(pred)
            latencies.extend(times)
            rows.append(
                {
                    "category": d.name,
                    "model": model,
                    "n": len(y),
                    "image_auc": float(row["image_auc"]),
                    "accuracy": accuracy_score(y, pred),
                    "precision": precision_score(y, pred, zero_division=0),
                    "recall": recall_score(y, pred),
                    "f1": f1_score(y, pred),
                    "fp": int(sum(pred & (y == 0))),
                    "fn": int(sum(~pred & (y == 1))),
                    "pixel_auc": row.get("pixel_auc", ""),
                    "aupro": row.get("aupro", ""),
                    "p50_ms": np.median(times),
                    "p95_ms": np.percentile(times, 95),
                    "size_mib": row.get("size_mib", ""),
                }
            )
        assert len(all_y) == 1725 and sum(all_y) == 1258
        metrics.extend(rows)

        def avg(k, rows=rows):
            return np.mean([float(r[k]) for r in rows]) if rows[0][k] != "" else ""

        results.append(
            {
                "model": model,
                "image_auc": avg("image_auc"),
                "accuracy": avg("accuracy"),
                "pooled_accuracy": accuracy_score(all_y, all_pred),
                "precision": avg("precision"),
                "recall": avg("recall"),
                "f1": avg("f1"),
                "pixel_auc": avg("pixel_auc"),
                "aupro": avg("aupro"),
                "p50_ms": np.median(latencies),
                "p95_ms": np.percentile(latencies, 95),
                "max_ms": max(latencies),
                "size_mib": avg("size_mib"),
            }
        )
    save(root / "categories.csv", metrics)
    save(root / "overall.csv", results)


if __name__ == "__main__":
    summarize()
