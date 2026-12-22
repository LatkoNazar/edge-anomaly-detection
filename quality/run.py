"""Native CPU evaluation and calibrated graph creation for the 256px study."""

import json
import sys
import time

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

from quality.cache import CATS, OUT
from shared.runtime import session

NAMES = ["patchcore", "student_teacher", "efficientad"]


def inputs(x):
    return np.ascontiguousarray(
        (
            (x.astype(np.float32) / 255 - np.array([0.485, 0.456, 0.406], np.float32))
            / np.array([0.229, 0.224, 0.225], np.float32)
        ).transpose(0, 3, 1, 2)
    )


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter(x)

    def get_next(self):
        v = next(self.it, None)
        return {"image": v[None]} if v is not None else None


def run(cat, name):
    d = OUT / cat
    info = json.loads((d / "split.json").read_text())
    n = info["fit"]
    rgb = np.load(d / "rgb.npy", mmap_mode="r")
    xs = inputs(rgb[n:])
    path = d / (name + ".onnx")
    for mode in ["fp32", "int8"]:
        tag = name + "_" + mode
        if mode == "int8":
            dst = d / (tag + ".onnx")
            quantize_static(
                str(path),
                str(dst),
                Reader(inputs(rgb[:16])),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                reduce_range=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["Conv"],
                extra_options={"CalibTensorRangeSymmetric": False},
            )
            path = dst
        engine = session(path)
        maps = []
        elapsed = []
        for x in xs:
            start = time.perf_counter()
            a = engine.run(None, {"image": x[None]})[0][0, 0]
            elapsed.append((time.perf_counter() - start) * 1000)
            maps.append(a)
        assert np.isfinite(maps).all()
        np.savez(d / (tag + ".npz"), maps=maps, ms=elapsed)
        print(cat, tag, np.median(elapsed), flush=True)
        del engine


if __name__ == "__main__":
    for cat in CATS:
        name = sys.argv[1]
        if name not in NAMES:
            raise ValueError(name)
        run(cat, name)
