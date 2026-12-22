"""Replay the first four nominal and four round-robin defect cases per category."""

import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image

cases = []
for cat in ("bottle", "metal_nut", "hazelnut"):
    folder = Path("benchmarks") / cat
    rows = {
        r["path"]: r for r in csv.DictReader((folder / "patchcore_rebuilt.csv").open())
    }
    limit = float(
        next(
            r
            for r in csv.DictReader((folder / "summary.csv").open())
            if r["model"] == "patchcore_rebuilt"
        )["threshold"]
    )
    kinds = sorted({k.split("/")[1] for k in rows if "/good/" not in k})
    for i in range(4):
        for kind in ["good", kinds[i % len(kinds)]]:
            key = sorted(k for k in rows if k.split("/")[1] == kind)[
                i if kind == "good" else i // len(kinds)
            ]
            row = rows[key]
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
                    "ms": float(row["latency_ms"]),
                    "limit": limit,
                    "src": "data:image/png;base64,"
                    + base64.b64encode(b.getvalue()).decode(),
                }
            )
Path("video/cases.json").write_text(json.dumps(cases))
