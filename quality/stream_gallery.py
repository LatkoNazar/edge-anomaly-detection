"""Render the full local gallery. Do not publish MVTec images as MIT assets."""

import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion

from quality.cache import CATS, OUT, ROOT
from quality.stream import (
    DIR,
    REPORT,
    groups,
    key,
    local_score,
    records,
    score_maps,
    stream,
)


def encoded(b):
    return base64.b64encode(b).decode()


def image(im, fmt="WEBP"):
    data = io.BytesIO()
    im.save(data, fmt, quality=88)
    return "data:image/" + fmt.lower() + ";base64," + encoded(data.getvalue())


def main(dest):
    y, paths, s = np.array(records()).T
    x = np.load(DIR / "global.npy")
    train = stream(s == "fit")
    rgb = {c: np.load(OUT / c / "rgb.npy", mmap_mode="r") for c in CATS}
    idx = {(c, p): i for c in CATS for i, p in enumerate(paths[y == c])}
    q = np.flatnonzero(s != "fit")
    index = {(y[i], paths[i]): j for j, i in enumerate(q)}
    banks = {}
    for h in ["none", *CATS]:
        b = groups(x, train[y[train] != h])
        weights = np.load(DIR / (h + "_weights.npy"))
        banks[h] = [
            (np.load(DIR / (key(t) + ".npy"), mmap_mode="r"), w, t[0])
            for t, w in zip(b, weights)
        ]

    def photo(c, p):
        return image(Image.fromarray(rgb[c][idx[c, p]]))

    refs = {
        str(j): [y[i], photo(y[i], paths[i])]
        for j, (_, _, i) in enumerate(banks["none"])
    }

    def result(r):
        c, p, h = r["category"], r["path"], r["hidden"]
        d, w, _i = banks[h][int(r["bank"])]
        a = score_maps(d[index[c, p]][None]) * w
        assert np.isclose(local_score(a)[0], float(r["local"]), atol=1e-5)
        v = np.clip(a[0] * 100, 0, 255).round().astype("uint8")
        return [
            r["decision"],
            float(r["novelty"]),
            float(r["local"]),
            r["nearest"],
            encoded(v.tobytes()),
            int(r["bank"]),
        ]

    with (REPORT / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    hidden = {(r["category"], r["path"]): r for r in rows if r["truth"] == "new"}
    cases = []
    for r in rows:
        if r["hidden"] != "none":
            continue
        c, p = r["category"], r["path"]
        gt = ""
        if r["truth"] == "defect":
            path = (
                ROOT
                / c
                / p.replace("test/", "ground_truth/").replace(".png", "_mask.png")
            )
            mask = np.array(Image.open(path).convert("L").resize((256, 256))) > 30
            edge = binary_dilation(mask) ^ binary_erosion(mask)
            overlay = np.zeros((256, 256, 4), dtype=np.uint8)
            overlay[edge] = [13, 255, 239, 255]
            gt = image(Image.fromarray(overlay), "PNG")
        cases.append(
            [c, p[5:], r["truth"], result(r), result(hidden[c, p]), photo(c, p), gt]
        )
    html = Path(__file__).with_name("stream_gallery.html").read_text()
    dest.write_text(
        html.replace("GALLERY_DATA", json.dumps([cases, refs], separators=(",", ":")))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
