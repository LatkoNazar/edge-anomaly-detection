"""Local-only telemetry and optional batch-one ONNX CPU / PyTorch CUDA inference."""

import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from flask import Blueprint, abort, request

from quality.cache import CATS

api = Blueprint("station", __name__)
lock = Lock()


def cpu():
    try:
        import psutil

        return psutil.cpu_percent(interval=0.1)
    except ImportError:
        return None


def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        return int(data.splitlines()[0])
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return None


@api.get("/station/usage")
def usage():
    return {
        "cpu": cpu(),
        "gpu": gpu(),
        "cuda": os.getenv("STATION_CUDA") == "1",
        "dual": dual_enabled(),
    }


@lru_cache(maxsize=2)
def load_cpu(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.getenv("STATION_THREADS", "4"))
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def load_gpu(cat):
    from quality.gpu import restore

    return restore(cat, "patchcore").cuda().eval()


@api.post("/station/run/<cat>/<mode>")
def run(cat, mode):
    if cat not in CATS or mode not in ("cpu", "cuda"):
        abort(404)
    if (
        request.mimetype != "application/octet-stream"
        or request.content_length != 3 * 256 * 256 * 4
    ):
        abort(400)
    x = np.frombuffer(request.get_data(), dtype="<f4").reshape(1, 3, 256, 256)
    if not np.isfinite(x).all() or np.abs(x).max() > 5:
        abort(400)
    with lock:
        if mode == "cpu":
            SITE = Path(os.getenv("STATION_SITE", "artifacts/site")).resolve()
            path = SITE / cat / "edge.onnx"
            if not path.exists():
                abort(404)
            net = load_cpu(path)
            start = time.perf_counter()
            result = net.run(None, {"image": x})[0]
        else:
            if os.getenv("STATION_CUDA") != "1":
                abort(404)
            import torch

            net = load_gpu(cat)
            with torch.inference_mode():
                start = time.perf_counter()
                result = net(torch.from_numpy(x.copy()).cuda()).cpu().numpy()
        ms = (time.perf_counter() - start) * 1000
    return (
        result.astype("<f4").tobytes(),
        200,
        {
            "Content-Type": "application/octet-stream",
            "X-Inference-Ms": str(ms),
        },
    )


# Reuse a single inference thread across Flask requests. Model.grid is mutable.
dual_worker = ThreadPoolExecutor(max_workers=1)


def dual_enabled():
    return os.getenv("STATION_DUAL") == "1"


@lru_cache(maxsize=3)
def load_dual(cat, mode):
    from quality.inspect import Inspector

    return Inspector(
        cat,
        root=Path(os.getenv("STATION_MODELS", "artifacts/quality")),
        device="cpu" if mode.startswith("cpu") else "cuda",
        fp32=mode.endswith("32"),
        indexed=mode in ("cpu", "cpu_live"),
        live=mode == "cpu_live"
        or (mode == "cuda" and os.getenv("STATION_EXHAUSTIVE") != "1"),
    )


def dual_predict(cat, mode, raw, h, w):
    import torch

    from quality.models import inputs

    n = 6 if mode.startswith("cpu") else 2
    if torch.get_num_threads() != n:
        torch.set_num_threads(n)
    engine = load_dual(cat, mode)
    if engine.live:
        t = time.perf_counter()
        with torch.inference_mode():
            a, b = engine.fast.rgb(raw, h, w)
    else:
        pixels = np.frombuffer(raw, np.uint8)
        x = inputs(pixels[: h * w * 3].reshape(1, h, w, 3))
        y = inputs(pixels[h * w * 3 :].reshape(1, 256, 256, 3))
        t = time.perf_counter()
        a, b = engine.maps(x, y)
    elapsed = (time.perf_counter() - t) * 1000
    return (
        b"".join(
            x.astype("<f4", copy=False).tobytes() for x in (a, b, *engine.params[:2])
        ),
        elapsed,
        mode == "cpu_live" and engine.fast.early,
    )


@api.post("/station/dual/<cat>/<mode>")
def dual_route(cat, mode):
    if (
        not dual_enabled()
        or cat not in CATS
        or mode not in ("cpu", "cpu_live", "cpu32", "cuda", "cuda32")
    ):
        abort(404)
    if mode.startswith("cuda") and os.getenv("STATION_CUDA") != "1":
        abort(404)
    h, w = {"screw": (320, 960), "capsule": (480, 800)}.get(cat, (640, 640))
    if request.mimetype != "application/octet-stream" or request.content_length != 3 * (
        h * w + 256**2
    ):
        abort(400)
    raw = request.get_data()
    with lock:
        result, ms, lower = dual_worker.submit(
            dual_predict, cat, mode, raw, h, w
        ).result()
    return (
        result,
        200,
        {
            "Content-Type": "application/octet-stream",
            "X-Inference-Ms": str(ms),
            "X-Score-Lower-Bound": str(int(lower)),
        },
    )
