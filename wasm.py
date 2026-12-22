"""Fit and audit the web memory on ONNX Runtime Web's single-thread WASM backend."""

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score

from rebuild import select
from shared.images import read, split


def run(cat):
    target = Path("artifacts") / cat
    tmp = tempfile.TemporaryDirectory(
        dir="/dev/shm" if Path("/dev/shm").exists() else None
    )
    out = Path(tmp.name)
    root = Path("data/mvtec") / cat
    train, val = split(root)
    test = sorted((root / "test").glob("*/*.png"))
    data = train + val + test
    model = onnx.load(target / "patchcore_int8.onnx")
    feature = next(n.input[0] for n in model.graph.node if n.op_type == "MatMul")
    model.graph.value_info.append(
        onnx.helper.make_tensor_value_info(
            feature, onnx.TensorProto.FLOAT, [1, 144, 384]
        )
    )
    encoder = onnx.utils.Extractor(model).extract_model(["image"], [feature])
    onnx.save(encoder, out / "encoder.onnx")
    np.stack([read(p) for p in data]).tofile(out / "inputs.bin")
    subprocess.run(["node", "web/features.cjs", str(out)], check=True)
    feats = np.fromfile(out / "features.bin", np.float32).reshape(len(data), 144, 384)
    bank = select(feats[: len(train)].reshape(-1, 384))
    bank.T.copy().tofile(target / "web.bin")
    scores = []
    for f in feats[len(train) :]:
        dist = (f * f).sum(1)[:, None] + (bank * bank).sum(1) - 2 * (f @ bank.T)
        score = np.sqrt(dist.min(1).clip(0)).reshape(12, 12)
        scores.append(
            float(
                np.asarray(
                    Image.fromarray(score).resize((96, 96), Image.Resampling.BILINEAR)
                ).max()
            )
        )
    threshold = float(np.quantile(scores[: len(val)], 0.95))
    scores = np.array(scores[len(val) :])
    y = np.array([p.parent.name != "good" for p in test])
    d = Path("benchmarks") / cat
    d.mkdir(exist_ok=True)
    (d / "web.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "auc": roc_auc_score(y, scores),
                "accuracy": accuracy_score(y, scores > threshold),
            },
            indent=2,
        )
    )
    with (d / "web.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["path", "defect", "score", "encoder_ms"])
        w.writerows(
            (p.relative_to(root), int(label), s, t)
            for p, label, s, t in zip(
                test,
                y,
                scores,
                json.loads((out / "times.json").read_text())[-len(test) :],
            )
        )
    tmp.cleanup()
    print(cat, threshold, roc_auc_score(y, scores))


if __name__ == "__main__":
    run(sys.argv[1])
