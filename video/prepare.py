"""Replay the first four nominal and four round-robin defect cases per category."""

import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image


def read(name):
    with Path("benchmarks/edge", name + ".csv").open() as f:
        return list(csv.DictReader(f))


timings = read("live_video")
stats = {}
for trial in ("live", "exhaustive"):
    samples = [r for r in timings if r["trial"] == trial]
    stats[trial] = round(1000 * len(samples) / float(samples[0]["duration_ms"]), 2)
    if trial == "live":
        stats["frames"] = len(samples)
live = read("live")
cases = []
for cat in ("bottle", "metal_nut", "hazelnut"):
    rows = {r["path"]: r for r in live if r["product"] == cat}
    kinds = sorted({k.split("/")[1] for k in rows if "/good/" not in k})
    for i in range(4):
        for kind in ["good", kinds[i % len(kinds)]]:
            key = sorted(k for k in rows if k.split("/")[1] == kind)[
                i if kind == "good" else i // len(kinds)
            ]
            row = rows[key]
            limit = float(row["threshold"])
            assert (float(row["score"]) > limit) == bool(int(row["reject"]))
            b = io.BytesIO()
            with Image.open(Path("data/mvtec") / cat / key) as im:
                im.convert("RGB").resize((200, 200), Image.Resampling.LANCZOS).save(
                    b, "PNG"
                )
            cases.append(
                {
                    "cat": cat,
                    "ref": kind,
                    "name": key,
                    "score": float(row["score"]),
                    "ms": float(row["model_ms"]),
                    "limit": limit,
                    "rechecked": bool(int(row["rechecked"])),
                    "src": "data:image/png;base64,"
                    + base64.b64encode(b.getvalue()).decode(),
                }
            )
Path("video/cases.json").write_text(json.dumps({"cases": cases, "stats": stats}))
