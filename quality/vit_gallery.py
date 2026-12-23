"""Build a self-contained error audit from local images and measured maps."""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from quality.cache import CATS, OUT, ROOT
from quality.detail import detail_view
from quality.dual import filtered
from quality.vit_report import DEST, index, read


def encode(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def heat(a, m):
    m = m / np.maximum(1e-8, m.max())
    s = np.asarray(
        Image.fromarray(m).resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR)
    )
    alpha = ((s - 0.5) * 1.7).clip(0, 0.85)[:, :, None]
    color = np.stack([s * 0 + 255, (1 - s) * 410, s * 0 + 12], -1)
    return encode((a * (1 - alpha) + color * alpha).clip(0, 255).astype("uint8"))


def main():
    raw = read(DEST / "decisions.csv")
    hybrid, dino = [
        index([r for r in raw if r["profile"] == name])
        for name in ["q_geometric", "q_detail_relative"]
    ]
    base = index(read(DEST.parent / "edge/relative.csv"))
    items = []
    for c in CATS:
        d = OUT / c
        info = json.loads((d / "split.json").read_text())
        cnn = (
            filtered(np.load(d / "detail.npz")["maps"])
            * np.load(d / "relative.npz")["wa"]
        )
        vit = (
            np.load(d / "vit.npz")["a"]
            * np.load(d / "vit_q_detail_relative.npz")["q_detail"]
        )
        for i, p in enumerate(info["files"][info["fit"] :]):
            if i < info["val"]:
                continue
            key = c, p
            pred = [z[key] for z in [base, dino, hybrid]]
            bad = [x["defect"] != x["reject"] for x in pred]
            if not (bad[0] or bad[2]):
                continue
            im = Image.open(ROOT / c / p).convert("RGB")
            ref = np.array(im.resize((512, 512)))
            item = Path(p)
            if item.parent.name != "good":
                mask = (
                    Image.open(
                        ROOT
                        / c
                        / "ground_truth"
                        / item.parent.name
                        / (item.stem + "_mask.png")
                    )
                    .convert("L")
                    .resize((512, 512))
                )
                hit = np.asarray(mask) > 0
                ref[binary_dilation(hit, iterations=3) & ~hit] = [0, 255, 211]
            view = detail_view(im, c)
            view = np.array(
                Image.fromarray(view).resize(
                    (512, round(512 * view.shape[0] / view.shape[1]))
                )
            )
            items.append(
                {
                    "cat": c,
                    "file": p[5:],
                    "group": 0 if not bad[0] else 2 if bad[2] else 1,
                    "truth": pred[0]["defect"] == "1",
                    "decisions": [int(x["reject"]) for x in pred],
                    "ratio": [float(x["score"]) / float(x["threshold"]) for x in pred],
                    "pictures": [encode(ref), heat(view, cnn[i]), heat(view, vit[i])],
                }
            )
    page = Path(__file__).with_name("vit_gallery.html").read_text()
    Path(sys.argv[1]).write_text(page.replace('"__CASES__"', json.dumps(items)))
    print(len(items))


if __name__ == "__main__":
    main()
