"""Inspect a local photo or replay the official test set from frozen bundles."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from benchmark_report import save
from quality.cache import CATS, OUT, ROOT
from quality.detail import detail_view, load, score, unpack
from quality.dual import combine
from quality.models import inputs


class Inspector:
    def __init__(
        self, cat, root=OUT, device="cuda", fp32=False, indexed=True, live=False
    ):
        dtype = torch.float32 if device == "cpu" or fp32 else torch.float16
        d = root / cat
        self.cat = cat
        self.live = live
        state, q = torch.load(d / "detail.pt", map_location="cpu", weights_only=True)
        self.model = load(state, device, dtype)
        self.detail = unpack(q, device, dtype)
        self.context = unpack(
            torch.load(d / "context.pt", map_location="cpu", weights_only=True),
            device,
            dtype,
        )
        with np.load(d / "relative.npz") as f:
            self.params = (f["wa"], f["wb"], f["baseline"])
            self.limit = float(f["threshold"])

        self.fast = None
        if live and device == "cpu" and (not indexed or fp32):
            raise ValueError("CPU live search requires the indexed model")
        if live and device == "cuda":
            if fp32:
                raise ValueError("Live search requires CUDA FP16")
            from quality.live import Live

            self.fast = Live(self)
        elif device == "cpu" and indexed:
            from quality.fast import Cpu

            self.fast = Cpu(self)

    def live_metadata(self):
        if not self.live:
            return {}
        if hasattr(self.fast, "early"):
            return {"lower_bound": int(self.fast.early)}
        return {"rechecked": int(self.fast.rechecked)}

    @torch.inference_mode()
    def maps(self, x, y):
        if self.fast is not None:
            a, b = self.fast.run(x, y)
        else:
            a = score(self.model, self.detail, x)[:, 0].cpu().numpy()
            b = score(self.model, self.context, y)[:, 0].cpu().numpy()
        return a, b

    @torch.inference_mode()
    def predict(self, path):
        start = time.perf_counter()
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        detail = detail_view(rgb, self.cat)
        context = np.asarray(rgb.resize((256, 256), Image.Resampling.BILINEAR))
        if self.live:
            raw = detail.tobytes() + context.tobytes()
            t = time.perf_counter()
            a, b = self.fast.rgb(raw, *detail.shape[:2])
        else:
            x, y = inputs(detail[None]), inputs(context[None])
            t = time.perf_counter()
            a, b = self.maps(x, y)
        ms = (time.perf_counter() - t) * 1000
        s = float(combine(a, b, *self.params)[0])
        return {
            **self.live_metadata(),
            "score": s,
            "threshold": self.limit,
            "reject": int(s > self.limit),
            "model_ms": round(ms, 5),
            "file_ms": round((time.perf_counter() - start) * 1000, 5),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--category", choices=CATS)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", type=Path)
    group.add_argument("--replay", type=Path)
    p.add_argument(
        "--live", action="store_true", help="Use the live CPU or CUDA webcam path"
    )
    args = p.parse_args()
    torch.set_num_threads(6 if args.device == "cpu" else 2)
    if args.inspect:
        if not args.category:
            p.error("--category required for --inspect")
        print(
            json.dumps(
                Inspector(
                    args.category, args.root, args.device, live=args.live
                ).predict(args.inspect)
            )
        )
        return
    rows = []
    with open("benchmarks/edge/relative.csv") as f:
        expected = list(csv.DictReader(f))
    for c in CATS:
        engine = Inspector(c, args.root, args.device, live=args.live)
        cases = [r for r in expected if r["product"] == c]
        for _ in range(5):
            engine.predict(ROOT / c / cases[0]["path"])
        for r in cases:
            result = engine.predict(ROOT / c / r["path"])
            rows.append(dict(product=c, path=r["path"], **result))
        print(
            c,
            sum(
                int(x["reject"]) != int(y["reject"])
                for x, y in zip(cases, rows[-len(cases) :])
            ),
            flush=True,
        )
    save(args.replay, rows)


if __name__ == "__main__":
    main()
