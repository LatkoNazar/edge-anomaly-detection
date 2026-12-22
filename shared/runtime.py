import numpy as np
import onnxruntime as ort
from PIL import Image

from shared.images import SIZE


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict(model, x):
    raw = model.run(None, {"image": x[None]})[0][0, 0]
    if not np.isfinite(raw).all():
        raise ValueError("Invalid anomaly map")
    return np.asarray(
        Image.fromarray(raw).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )
