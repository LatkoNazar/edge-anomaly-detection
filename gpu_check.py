"""Validate PyTorch CUDA vs ONNX CPU PatchCore scores across the full test set."""

import csv
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image
from torchvision.models import resnet18

from approaches.patchcore import PatchCore
from shared.images import read


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    backbone = resnet18(weights=None)
    backbone.load_state_dict(
        torch.load("artifacts/resnet.pth", map_location="cpu", weights_only=True)
    )
    net = PatchCore(backbone).eval().cuda()
    print(torch.cuda.get_device_name())
    with open("benchmarks/gpu.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["category", "path", "ms", "score", "cpu_score"])
        for path in sorted(Path("benchmarks").glob("*/patchcore.csv")):
            category = path.parent.name
            graph = onnx.load(Path("artifacts") / category / "patchcore.onnx").graph
            w = next(
                onnx.numpy_helper.to_array(v)
                for v in graph.initializer
                if list(v.dims) == [384, 256]
            )
            net.bank = torch.from_numpy(w.T.copy()).cuda()
            root = Path("data/mvtec") / category
            records = list(csv.DictReader(path.open()))
            samples = [torch.from_numpy(read(root / r["path"]))[None] for r in records]
            for _ in range(10):
                net(samples[0].cuda())
            torch.cuda.synchronize()
            delta = []
            for x, r in zip(samples, records):
                start = time.perf_counter()
                y = net(x.cuda())[0, 0].cpu().numpy()
                score = float(
                    np.asarray(
                        Image.fromarray(y).resize((96, 96), Image.Resampling.BILINEAR)
                    ).max()
                )
                ms = (time.perf_counter() - start) * 1000
                writer.writerow([category, r["path"], ms, score, r["score"]])
                delta.append(abs(score - float(r["score"])))
            print(category, len(records), max(delta), flush=True)


if __name__ == "__main__":
    main()
