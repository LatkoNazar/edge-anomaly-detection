"""Add paired DINO decisions and anomaly maps to the local stream gallery."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from quality.online import DEST, REPORT, records
from quality.stream_gallery import encoded


def main(source, dest):
    template = Path(__file__).with_name("stream_gallery.html").read_text()
    before, after = template.split("GALLERY_DATA")
    text = source.read_text()
    if not text.startswith(before) or not text.endswith(after):
        raise ValueError("Regenerate the stream gallery from the current template")
    rows, _ = json.loads(text[len(before) : -len(after)])
    indices = {(c, p): i for i, (c, p, _) in enumerate(records())}
    with (REPORT / "predictions.csv").open() as f:
        audit = {(r["category"], r["path"], r["hidden"]): r for r in csv.DictReader(f)}
    with (REPORT / "proxy_changes.csv").open() as f:
        changes = {
            (r["category"], r["path"], r["hidden"]): r["proxy_decision"]
            for r in csv.DictReader(f)
        }
    with (REPORT / "damage_alerts.csv").open() as f:
        damage = {
            (r["category"], r["path"], r["hidden"]): [
                float(r["ratio"]),
                float(r["intact"]),
                r["anchored"],
            ]
            for r in csv.DictReader(f)
        }
    maps = np.load(DEST / "maps.npz")
    for case in rows:
        c, path = case[:2]
        p = "test/" + path
        for h in ("none", c):
            r = audit[c, p, h]
            a = maps[f"{h}_{indices[c, p]}"]
            v = np.clip(a * 100, 0, 255).round().astype("uint8")
            case.append(
                [
                    r["decision"],
                    float(r["novelty"]),
                    float(r["local"]),
                    r["nearest"],
                    encoded(v.tobytes()),
                    r["change"],
                    float(r["angular"]),
                    float(r["patch"]),
                    changes.get((c, p, h), r["decision"]),
                    damage.get((c, p, h)),
                ]
            )
    view = Path(__file__).with_name("online_gallery.html").read_text()
    style = template.split("<style>")[1].split("</style>")[0]
    footer = template.split("<footer>")[1].split("</footer>")[0]
    paint = template[template.index("function paint") : template.index("function show")]
    dest.write_text(
        view.replace("/* STYLE_SLOT */", style)
        .replace("FOOT_SLOT", footer)
        .replace("/* PAINT_SLOT */", paint)
        .replace("CASE_SLOT", json.dumps(rows, separators=(",", ":")))
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
