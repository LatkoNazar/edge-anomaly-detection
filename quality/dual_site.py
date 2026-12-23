"""Pack the frozen two-scale detector and lossless inputs for the web station."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper
from PIL import Image

from quality.cache import CATS, OUT, ROOT
from quality.detail import detail_view, load, unpack
from quality.dual import combine
from quality.fast import partition
from quality.models import descriptors, encoder


class Features(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        self.model.grid = (image.shape[-2] // 8, image.shape[-1] // 8)
        return descriptors(self.model(image))


def export(path, state=None):
    # Retain BatchNorm until runtime folding so the original quantized
    # convolution weights can be embedded losslessly via DequantizeLinear.
    net = Features(
        load(state, "cpu", torch.float32) if state is not None else encoder()
    ).eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 3, 256, 256),
        str(path),
        opset_version=17,
        input_names=["image"],
        output_names=["patches"],
        dynamic_axes={"image": {2: "h", 3: "w"}, "patches": {1: "n"}},
        do_constant_folding=False,
    )
    if state is None:
        return
    m = onnx.load(path)
    g = m.graph
    nodes = []
    for t in list(g.initializer):
        if len(t.dims) != 4:
            continue
        q, scale = state[t.name.removeprefix("model.")]
        assert np.array_equal(numpy_helper.to_array(t), (q * scale).numpy())
        names = [t.name + suffix for suffix in (".i8", ".step", ".zero")]
        for name, x in zip(
            names,
            [q.numpy(), scale.flatten().numpy(), np.zeros(len(q), np.int8)],
            strict=True,
        ):
            g.initializer.append(numpy_helper.from_array(x, name))
        nodes.append(helper.make_node("DequantizeLinear", names, [t.name], axis=0))
        g.initializer.remove(t)
    assert nodes
    for node in nodes:
        g.node.insert(0, node)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def build(site):
    torch.set_num_threads(1)
    meta = json.loads((site / "manifest.json").read_text())
    dest = site / "dual"
    dest.mkdir(exist_ok=True)
    export(dest / "reference.onnx")
    manifest = {}
    for c in CATS:
        d = OUT / c
        state, q = torch.load(d / "detail.pt", weights_only=True, map_location="cpu")
        if not manifest:
            export(dest / "encoder.onnx", state)
        ids = partition(unpack(q, "cpu", torch.float32).T.contiguous())
        small = torch.load(d / "context.pt", weights_only=True, map_location="cpu")
        f = np.load(d / "relative.npz")
        n = json.loads((d / "split.json").read_text())["val"]
        ranks = combine(
            np.load(d / "detail.npz")["maps"][:n],
            np.load(d / "context.npz")["maps"][:n],
            f["wa"],
            f["wb"],
            f["baseline"],
        )
        with (dest / (c + ".bin")).open("wb") as out:
            for v in (
                f["wa"].astype("<f4"),
                f["wb"].astype("<f4"),
                q.numpy(),
                small.numpy(),
                ids.numpy().astype("<u2"),
            ):
                out.write(v.tobytes())
        info = manifest[c] = {
            "shape": f["wa"].shape,
            "rows": len(q),
            "limit": float(f["threshold"]),
            "base": f["baseline"].tolist(),
            "ranks": sorted(map(float, ranks)),
            "geometry": [],
        }
        for i, r in enumerate(meta[c]["samples"]):
            geo = {}
            with Image.open(ROOT / c / "test" / r["name"] / r["file"]) as im:
                a = detail_view(im.convert("RGB"), c, geometry=geo)
            Image.fromarray(a).save(dest / f"{c}-{i}.png", compress_level=1)
            info["geometry"].append(geo)
        print(c, flush=True)
    for name in (
        "app.js",
        "index.html",
        "style.css",
        "dual.js",
        "dual-worker.js",
        "dual.wasm",
    ):
        shutil.copyfile(Path("web") / name, site / name)
    (dest / "models.json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
