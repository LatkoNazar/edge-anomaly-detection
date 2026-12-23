"""Same-thread test of spatial downsampling, bank pruning and INT8 together."""

import json

import numpy as np
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from PIL import Image

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.edge import DEST, engine, pack, predict
from quality.metrics import calibrate, scores
from quality.models import Retrieval, encoder, inputs, select
from quality.run import Reader
from train import export


def main():
    torch.set_num_threads(1)
    rows = []
    for cat in CATS:
        d = OUT / cat
        info = json.loads((d / "split.json").read_text())
        n, v = info["fit"], info["val"]
        x = inputs(
            np.stack(
                [
                    np.asarray(
                        Image.fromarray(im).resize(
                            (192, 192), Image.Resampling.BILINEAR
                        )
                    )
                    for im in np.load(d / "rgb.npy", mmap_mode="r")
                ]
            )
        )
        model = encoder(24).cuda()
        f = torch.cat([model(batch.cuda()).half() for batch in x[:n].split(8)])
        net = Retrieval(model, select(f)).eval()
        src = d / "small.onnx"
        export(net.cpu(), x[:1], src)
        tmp = d / "small_qdq.onnx"
        quantize_static(
            str(src),
            str(tmp),
            Reader(x[:16].numpy()),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            reduce_range=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["Conv"],
        )
        dst = d / "small_int8.onnx"
        pack(tmp, dst)
        infer = engine(dst, 4)
        for _ in range(5):
            predict(infer, x[n].numpy())
        a, ms = map(np.array, zip(*(predict(infer, item) for item in x[n:].numpy())))
        w, t = calibrate(a, v)
        np.savez(d / "small.npz", maps=a, ms=ms, weights=w, limit=t)
        vals = scores(a * w)[v:]
        for path, value, elapsed in zip(info["files"][n + v :], vals, ms[v:]):
            rows.append(
                {
                    "product": cat,
                    "path": path,
                    "score": float(value),
                    "threshold": t,
                    "defect": int("/good/" not in path),
                    "reject": int(value > t),
                    "ms": round(elapsed, 5),
                    "bytes": dst.stat().st_size,
                }
            )
        print(cat, np.median(ms), flush=True)
    save(DEST / "small.csv", rows)


if __name__ == "__main__":
    main()
