"""Rebuild the memory in the deployed INT8 feature space using fit normals only."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from shared.images import read, split


def select(features):
    rng = np.random.default_rng(42)
    z = features @ rng.standard_normal((features.shape[1], 32), dtype=np.float32)
    distances = np.full(len(z), np.inf, np.float32)
    ids = []
    i = 0
    for _ in range(256):
        ids.append(i)
        diff = z - z[i]
        np.minimum(distances, np.einsum("ij,ij->i", diff, diff), out=distances)
        i = int(distances.argmax())
    return features[ids]


def rebuild(category):
    folder = Path("artifacts") / category
    src = folder / "patchcore_int8.onnx"
    model = onnx.load(src)
    graph = model.graph
    feature = next(n.input[0] for n in graph.node if n.op_type == "MatMul")
    graph.output.append(
        helper.make_tensor_value_info(feature, TensorProto.FLOAT, [1, 144, 384])
    )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    engine = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    paths, _ = split(Path("data/mvtec") / category)
    bank = select(
        np.concatenate(
            [engine.run([feature], {"image": read(p)[None]})[0][0] for p in paths]
        )
    )
    del graph.output[-1]
    modified = 0
    for v in graph.initializer:
        if list(v.dims) == [256, 384]:
            v.CopyFrom(numpy_helper.from_array(bank**2, v.name))
            modified += 1
        elif list(v.dims) == [384, 256]:
            v.CopyFrom(numpy_helper.from_array(bank.T.copy(), v.name))
            modified += 1
    assert modified == 2
    onnx.checker.check_model(model)
    onnx.save(model, folder / "patchcore_rebuilt.onnx")


if __name__ == "__main__":
    rebuild(sys.argv[1])
