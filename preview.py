"""Export the four FP32 demo panels used in the README."""

import base64
from pathlib import Path

from PIL import Image

from demo.app import analyze

if __name__ == "__main__":
    with Image.open("data/mvtec/bottle/test/broken_small/000.png") as im:
        original, results = analyze(im, "")
    for name, url in [("input", original)] + [
        (r["title"].lower().replace("–", "-"), r["heat"]) for r in results
    ]:
        Path("docs", name + ".png").write_bytes(base64.b64decode(url.split(",")[1]))
