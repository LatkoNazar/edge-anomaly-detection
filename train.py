import hashlib
import subprocess
import sys
from pathlib import Path

import torch

from approaches.distillation import Distillation, fit, teacher
from shared.images import read, split


def weight(name, url, digest):
    path = Path("artifacts") / name
    if not path.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(path)], check=True
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    return path


def export(net, x, path):
    torch.onnx.export(
        net,
        x[:1],
        path,
        input_names=["image"],
        output_names=["map"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    device = "cuda" if "--cuda" in sys.argv else "cpu"
    category = sys.argv[1] if len(sys.argv) > 1 else "bottle"
    out = Path("artifacts") / category
    out.mkdir(parents=True, exist_ok=True)
    paths, _ = split(Path("data/mvtec") / category)
    x = torch.stack([torch.from_numpy(read(p)) for p in paths])
    t = teacher(
        weight(
            "teacher.zip",
            "https://github.com/open-edge-platform/anomalib/releases/download/efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
            "c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a",
        )
    )
    xc = x.to(device)
    t.to(device)
    targets = torch.cat([t(batch) for batch in xc.split(8)])
    for name in ("student_teacher", "efficientad"):
        torch.manual_seed(42)
        print(name, flush=True)
        t.to(device)
        net = fit(
            Distillation(t, targets, name == "efficientad").to(device), xc, targets, 12
        )
        export(net.cpu(), x, out / (name + ".onnx"))
    from approaches.patchcore import build

    torch.manual_seed(42)
    model = build(
        weight(
            "resnet.pth",
            "https://download.pytorch.org/models/resnet18-f37072fd.pth",
            "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
        ),
        x,
    )
    export(model, x, out / "patchcore.onnx")
