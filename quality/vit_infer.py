"""Run one image or independently verify predictions using the packaged GPU models."""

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
from quality.detail import detail_view, score, unpack
from quality.detail import load as cnn_load
from quality.dual import filtered
from quality.models import inputs
from quality.vit import bank, load, predict, prepare
from quality.vit_eval import DEST, NEW, pool
from quality.vit_eval import predict as reduce_map


class Inspector:
    def __init__(self, model, cat, profile, root=OUT):
        self.model = model
        self.profile = profile
        self.keys = NEW[profile]
        self.cat = cat
        d = root / cat
        packed = torch.load(d / "vit.pt", map_location="cpu", weights_only=True)
        self.vit_banks = {
            k: bank(b)
            for k, b in zip(("q_detail", "q448"), packed, strict=True)
            if k in self.keys
        }
        if "detail" in self.keys:
            state, q = torch.load(
                d / "detail.pt", map_location="cpu", weights_only=True
            )
            self.cnn = cnn_load(state)
            self.cnn_banks = [
                unpack(q),
                unpack(
                    torch.load(d / "context.pt", map_location="cpu", weights_only=True)
                ),
            ]
        with np.load(d / f"vit_{profile}.npz") as f:
            self.params = {k: (f[k], float(f[k + "_base"])) for k in self.keys}
            self.limit = float(f["limit"])
            self.scale = f.get("scale")

    @torch.inference_mode()
    def run(self, path):
        start = time.perf_counter()
        with Image.open(path) as src:
            im = src.convert("RGB")
        arrays = prepare(im, self.cat)
        xs = [
            inputs(x[None])
            for key, x in zip(("q_detail", "q448"), arrays, strict=True)
            if key in self.vit_banks
        ]
        if "detail" in self.keys:
            cnn_x = [
                inputs(x[None])
                for x in [
                    detail_view(im, self.cat),
                    np.asarray(im.resize((256, 256), Image.Resampling.BILINEAR)),
                ]
            ]
        t = time.perf_counter()
        maps = dict(
            zip(
                self.vit_banks,
                predict(self.model, self.vit_banks.values(), xs),
                strict=True,
            )
        )
        if "detail" in self.keys:
            for key, b, x in zip(
                ("detail", "context"), self.cnn_banks, cnn_x, strict=True
            ):
                maps[key] = score(self.cnn, b, x)[0, 0].cpu().numpy()
        ms = (time.perf_counter() - t) * 1000
        pieces = []
        for k in self.keys:
            m = maps[k][None]
            if k in ("detail", "context"):
                m = filtered(m)
            pieces.append(reduce_map(m, *self.params[k]))
        value = float(pool(pieces, self.profile, self.scale)[0])
        return {
            "score": value,
            "threshold": self.limit,
            "reject": int(value > self.limit),
            "model_ms": round(ms, 5),
            "file_ms": round(1000 * (time.perf_counter() - start), 5),
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=NEW, required=True)
    p.add_argument("--category", choices=CATS)
    p.add_argument("--root", type=Path, default=OUT)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", type=Path)
    group.add_argument("--replay", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    model = load(args.root / "vit-int8.pt")
    if args.inspect:
        if not args.category:
            p.error("Specify --category")
        print(
            json.dumps(
                Inspector(model, args.category, args.profile, args.root).run(
                    args.inspect
                )
            )
        )
        return
    rows = []
    with (DEST / "decisions.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if r["profile"] == args.profile]
    for cat in CATS:
        engine = Inspector(model, cat, args.profile, args.root)
        cases = [r for r in reference if r["product"] == cat]
        for _ in range(5):
            engine.run(ROOT / cat / cases[0]["path"])
        for r in cases:
            out = engine.run(ROOT / cat / r["path"])
            rows.append(
                {"product": cat, "path": r["path"], "profile": args.profile, **out}
            )
        print(
            cat,
            sum(
                int(r["reject"]) != v["reject"]
                for r, v in zip(cases, rows[-len(cases) :], strict=True)
            ),
            flush=True,
        )
    save(args.replay, rows)


if __name__ == "__main__":
    main()
