"""Layer the three 256px detectors over the original fast web build."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
from PIL import Image

from quality.cache import CATS, OUT
from quality.metrics import NAMES, calibrate


def split_graph(src, target, common):
    m = onnx.load(src)
    key = "/encoder/Concat_1_output_0"
    m.graph.value_info.append(
        onnx.helper.make_tensor_value_info(
            key, onnx.TensorProto.FLOAT, [1, 384, 32, 32]
        )
    )
    ex = onnx.utils.Extractor(m)
    head = ex.extract_model(
        [key] if src.stem == "patchcore" else ["image", key], ["map"]
    )
    if not common.exists():
        onnx.save(ex.extract_model(["image"], [key]), common)
    onnx.checker.check_model(head)
    onnx.save(head, target)


def build(site):
    data = json.loads((site / "manifest.json").read_text())
    for cat in CATS:
        d = OUT / cat
        dest = site / cat
        info = json.loads((d / "split.json").read_text())
        rgb = np.load(d / "rgb.npy", mmap_mode="r")
        for i, s in enumerate(data[cat]["samples"]):
            idx = info["files"].index("test/" + s["name"] + "/" + s["file"])
            Image.fromarray(rgb[idx]).save(dest / f"input{i}.png")
        for model in NAMES:
            for mode in ("fp32", "int8"):
                tag = model + "_" + mode
                src = d / (model + ".onnx" if mode == "fp32" else tag + ".onnx")
                out = dest / (tag + ".onnx")
                if mode == "fp32":
                    split_graph(src, out, site / "encoder.onnx")
                else:
                    shutil.copy(src, out)
                w, t = calibrate(np.load(d / (tag + ".npz"))["maps"], info["val"])
                w.astype("<f4").tofile(dest / (tag + ".bin"))
                data[cat][tag] = t
    (site / "manifest.json").write_text(json.dumps(data))
    for name in ("app.js", "index.html", "style.css"):
        shutil.copy(Path("web") / name, site / name)

    if Path("artifacts/family.onnx").exists() and all(
        (OUT / c / "edge.npz").exists() for c in CATS
    ):
        from quality.deploy import deploy

        deploy(site)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
