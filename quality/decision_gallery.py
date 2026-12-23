"""Local gallery of the three actual inputs per decision. No network requests."""

import csv
import json
from pathlib import Path

from quality.vlm import REPORT, ROOT, photo


def main():
    with (REPORT / "pilot.csv").open() as f:
        rows = list(csv.DictReader(f))
    photos = {}
    for row in rows:
        ref = row["reference"]
        names = [
            ref + "/train/good/001.png",
            ref + "/train/good/002.png",
            row["product"] + "/" + row["path"],
        ]
        for name in names:
            if name not in photos:
                photos[name] = photo(ROOT / name)["image_url"]["url"]
        row["photos"] = names
    template = Path(__file__).with_name("decision_gallery.html").read_text()
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/decision-gallery.html").write_text(
        template.replace("PILOT_DATA", json.dumps([rows, photos]))
    )


if __name__ == "__main__":
    main()
