"""Prepare uint8 RGB tensors once. Keep the calibration and test splits separate."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from shared.images import split

SIZE = 256
ROOT = Path("data/mvtec")
OUT = Path("artifacts/quality")
CATS = [
    "screw",
    "grid",
    "bottle",
    "capsule",
    "pill",
    "metal_nut",
    "cable",
    "toothbrush",
    "tile",
    "transistor",
    "leather",
    "hazelnut",
    "carpet",
    "wood",
    "zipper",
]


def read(p):
    with Image.open(p) as im:
        return np.array(
            im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        )


def cache(cat):
    root = ROOT / cat
    d = OUT / cat
    d.mkdir(exist_ok=True, parents=True)
    a, b = split(root)
    paths = a + b + sorted((root / "test").glob("*/*.png"))
    with ThreadPoolExecutor(3) as pool:
        x = np.stack(list(pool.map(read, paths)))
    np.save(d / "rgb.npy", x)
    (d / "split.json").write_text(
        json.dumps(
            {
                "fit": len(a),
                "val": len(b),
                "files": [str(p.relative_to(root)) for p in paths],
            }
        )
    )
    print(cat, len(x), flush=True)


if __name__ == "__main__":
    for cat in CATS:
        cache(cat)
