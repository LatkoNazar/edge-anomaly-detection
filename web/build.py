"""Build a self-contained static distribution from evaluated local artifacts."""

import csv
import json
import shutil
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image


def build(out, modules):
    out.mkdir(parents=True, exist_ok=True)
    (out / ".nojekyll").touch()
    shutil.copy("docs/inspection-line.mp4", out / "inspection-line.mp4")
    for name in (
        "index.html",
        "sitemap.xml",
        "poster.jpg",
        "style.css",
        "dual.js",
        "dual-worker.js",
        "dual.wasm",
        "app.js",
        "ORT-LICENSE.txt",
        "ThirdPartyNotices.txt",
    ):
        shutil.copy(Path("web") / name, out / name)
    for name in (
        "ort.wasm.min.js",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    ):
        shutil.copy(modules / "onnxruntime-web/dist" / name, out / name)
    meta = {}
    for table in sorted(Path("benchmarks").glob("*/summary.csv")):
        cat = table.parent.name
        rows = {row["model"]: row for row in csv.DictReader(table.open())}
        if "patchcore_rebuilt" not in rows or not (table.parent / "web.json").exists():
            continue
        d = out / cat
        d.mkdir(exist_ok=True)
        samples = []
        root = Path("data/mvtec") / cat / "test"
        kinds = sorted(k for k in root.iterdir() if k.name != "good")
        for i in range(6):
            for k in [root / "good", kinds[i % len(kinds)]]:
                paths = sorted(k.glob("*.png"))
                p = paths[(i if k.name == "good" else i // len(kinds)) % len(paths)]
                dest = str(len(samples)) + ".png"
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    rgb.resize((96, 96), Image.Resampling.BILINEAR).save(d / dest)
                    rgb.resize((360, 360), Image.Resampling.BILINEAR).save(
                        d / ("view" + dest)
                    )
                samples.append({"name": k.name, "file": p.name})
        meta[cat] = {"samples": samples}
        for mode, key in [("int8", "patchcore_rebuilt"), ("fp32", "patchcore")]:
            src = Path("artifacts") / cat / (key + ".onnx")
            meta[cat][mode] = json.loads(src.with_suffix(".json").read_text())[
                "threshold"
            ]
            m = onnx.load(src)
            for v in list(m.graph.initializer):
                if list(v.dims) in ([384, 256], [256, 384]):
                    name = "bank" if v.dims[0] == 384 else "square"
                    if name == "bank":
                        numpy_helper.to_array(v).astype("<f4").tofile(
                            d / (mode + ".bin")
                        )
                    for n in m.graph.node:
                        for j, s in enumerate(n.input):
                            if s == v.name:
                                n.input[j] = name
                    m.graph.input.append(
                        helper.make_tensor_value_info(
                            name, TensorProto.FLOAT, list(v.dims)
                        )
                    )
                    m.graph.initializer.remove(v)
            if mode == "int8":
                shutil.copy(src.parent / "web.bin", d / "int8.bin")
                meta[cat][mode] = json.loads((table.parent / "web.json").read_text())[
                    "threshold"
                ]
            onnx.checker.check_model(m)
            path = (d if mode == "int8" else out) / (mode + ".onnx")
            if mode == "fp32" and path.exists():
                assert onnx.load(path).graph == m.graph
            else:
                onnx.save(m, path)
    (out / "manifest.json").write_text(json.dumps(meta))
    if meta and all(
        (Path("artifacts/quality") / cat / (model + "_" + mode + ".npz")).is_file()
        for cat in meta
        for model in ("student_teacher", "efficientad", "patchcore")
        for mode in ("fp32", "int8")
    ):
        from quality.site import build as layer

        layer(out)
    else:
        page = out / "index.html"
        html = page.read_text()
        html = (
            html.replace('<select id="detector"', '<select hidden id="detector"')
            .replace('<option value="fast">', '<option selected value="fast">')
            .replace(
                '<section class="comparison">', '<section hidden class="comparison">'
            )
        )
        page.write_text(html)
    print("Categories:", len(meta))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
