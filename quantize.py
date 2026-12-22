import sys
from pathlib import Path

import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.transformers.float16 import convert_float_to_float16

from shared.images import read, split


class Reader(CalibrationDataReader):
    def __init__(self, paths):
        self.paths = iter(paths)

    def get_next(self):
        p = next(self.paths, None)
        return {"image": read(p)[None]} if p else None


def convert(category):
    folder = Path("artifacts") / category
    paths, _ = split(Path("data/mvtec") / category)
    for name in ["student_teacher", "efficientad", "patchcore"]:
        src = folder / (name + ".onnx")
        quantize_static(
            str(src),
            str(folder / (name + "_int8.onnx")),
            Reader(paths[:32]),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Conv"],
        )
        fp16 = convert_float_to_float16(onnx.load(src), keep_io_types=True)
        onnx.save(fp16, folder / (name + "_fp16.onnx"))


if __name__ == "__main__":
    convert(sys.argv[1] if len(sys.argv) > 1 else "bottle")
