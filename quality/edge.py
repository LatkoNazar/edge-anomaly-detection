"""Deployment build and CPU measurements. Run after quality.run."""

import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from benchmark_report import save
from quality.cache import CATS, OUT
from quality.metrics import calibrate, scores
from quality.run import inputs

DEST = Path("benchmarks/edge")
KEEP = 704


def pack(src, dst):
    model = onnx.load(src)
    g = model.graph
    old = next(x for x in g.initializer if x.name == "bank")
    x = numpy_helper.to_array(old)[:, :KEEP]
    scale = np.float32(x.max() / 127)
    quant = np.rint(x / scale).clip(-127, 127).astype("int8")
    g.initializer.remove(old)
    for name, v in zip(
        ["packed", "bank_scale", "bank_zero"], [quant, scale, np.int8(0)]
    ):
        g.initializer.append(numpy_helper.from_array(np.asarray(v), name))
    g.node.insert(
        0,
        helper.make_node(
            "DequantizeLinear", ["packed", "bank_scale", "bank_zero"], ["bank"]
        ),
    )
    for info in g.value_info:
        if info.name == "/MatMul_output_0":
            info.type.tensor_type.shape.dim[-1].dim_value = KEEP
    onnx.checker.check_model(model)
    onnx.save(model, dst)


def engine(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict(model, x):
    start = time.perf_counter()
    result = model.run(None, {"image": x[None]})[0][0, 0]
    return result, (time.perf_counter() - start) * 1000


def main():
    DEST.mkdir(exist_ok=True)
    allrows = []
    for cat in CATS:
        d = OUT / cat
        info = json.loads((d / "split.json").read_text())
        start, n = info["fit"], info["val"]
        rgb = np.load(d / "rgb.npy", mmap_mode="r")[start:]
        paths = info["files"][start + n :]
        fp = d / "patchcore.onnx"
        edge = d / "edge.onnx"
        pack(d / "patchcore_int8.onnx", edge)
        for tag, path, threads, exposure in [
            ("fp32", fp, 1, 1),
            ("fp32_4", fp, 4, 1),
            ("edge", edge, 4, 1),
            ("dim", edge, 4, 0.8),
            ("bright", edge, 4, 1.2),
        ]:
            model = engine(path, threads)
            x = inputs(
                rgb
                if exposure == 1
                else np.clip(rgb * exposure, 0, 255).astype("uint8")
            )
            for _ in range(5):
                predict(model, x[0])
            maps, ms = map(np.asarray, zip(*(predict(model, item) for item in x)))
            if exposure == 1:
                w, limit = calibrate(maps, n)
                if tag == "edge":
                    np.savez(d / "edge.npz", maps=maps, ms=ms, weights=w, limit=limit)
            values = scores(maps * w)[n:]
            for p, v, t in zip(paths, values, ms[n:]):
                allrows.append(
                    {
                        "product": cat,
                        "path": p,
                        "run": tag,
                        "score": float(v),
                        "threshold": limit,
                        "defect": int("/good/" not in p),
                        "reject": int(v > limit),
                        "ms": round(t, 5),
                        "bytes": path.stat().st_size,
                    }
                )
            del model
            print(cat, tag, np.median(ms[n:]), flush=True)
    save(DEST / "decisions.csv", allrows)
    stats = []
    for tag in ("fp32", "fp32_4", "edge", "dim", "bright"):
        rows = [r for r in allrows if r["run"] == tag]
        y = np.array([r["defect"] for r in rows])
        pred = np.array([r["reject"] for r in rows])
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary")
        ms = [r["ms"] for r in rows]
        stats.append(
            {
                "run": tag,
                "n": len(y),
                "accuracy": np.mean(y == pred),
                "precision": p,
                "recall": r,
                "f1": f,
                "auc_pooled": roc_auc_score(
                    y, [r["score"] / r["threshold"] for r in rows]
                ),
                "misses": sum((y == 1) & (pred == 0)),
                "false_alarms": sum((y == 0) & (pred == 1)),
                "p50": np.median(ms),
                "p95": np.percentile(ms, 95),
                "maximum": max(ms),
                "bytes": max(r["bytes"] for r in rows),
            }
        )
    save(DEST / "runs.csv", stats)


if __name__ == "__main__":
    main()
