"""Layer the compact graph, its calibration, and the auxiliary CNN onto a site."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np

from quality.cache import CATS, OUT
from quality.metrics import calibrate, scores


def deploy(site):
    data = json.loads((site / "manifest.json").read_text())
    for cat in CATS:
        d = OUT / cat
        n = json.loads((d / "split.json").read_text())["val"]
        shutil.copy(d / "edge.onnx", site / cat / "edge.onnx")
        ranks = {}
        for tag in ["edge"] + [
            f"{name}_{mode}"
            for name in ["patchcore", "student_teacher", "efficientad"]
            for mode in ["int8", "fp32"]
        ]:
            maps = np.load(d / (tag + ".npz"))["maps"]
            w, t = calibrate(maps, n)
            if tag == "edge":
                data[cat][tag] = float(t)
                w.astype("<f4").tofile(site / cat / "edge.bin")
            ranks[tag] = sorted(map(float, scores(maps[:n] * w)))
        data[cat]["calibration"] = ranks
    (site / "manifest.json").write_text(json.dumps(data))
    shutil.copy("artifacts/family.onnx", site / "family.onnx")
    for name in [
        "index.html",
        "app.js",
        "style.css",
        "dual.js",
        "dual-worker.js",
        "dual.wasm",
    ]:
        shutil.copy(Path("web") / name, site / name)


if __name__ == "__main__":
    deploy(Path(sys.argv[1]))
