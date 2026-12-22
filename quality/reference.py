"""GPU-only ViT patch retrieval reference. Kept separate from edge exports."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import Dinov2Model

from quality.cache import CATS, OUT, ROOT
from quality.metrics import calibrate, scores
from quality.models import inputs, smooth

MODEL = Path("artifacts/dino")
REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"


def fetch():
    MODEL.mkdir(exist_ok=True, parents=True)
    for name, digest in [
        (
            "config.json",
            "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
        ),
        (
            "model.safetensors",
            "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
        ),
    ]:
        p = MODEL / name
        if not p.exists():
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "4",
                    f"https://huggingface.co/facebook/dinov2-small/resolve/{REV}/{name}",
                    "-o",
                    str(p),
                ],
                check=True,
            )
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest


SIDE = 560 if "--large" in sys.argv else 448
GRID = SIDE // 14


def read(p):
    with Image.open(p) as im:
        return np.asarray(
            im.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--category", choices=CATS)
    args = parser.parse_args()
    if args.inspect and not args.category:
        parser.error("--inspect needs --category")
    torch.set_num_threads(2)
    fetch()
    model = (
        Dinov2Model.from_pretrained(MODEL, local_files_only=True).eval().half().cuda()
    )

    def features(x):
        layers = model(x.cuda().half(), output_hidden_states=True).hidden_states
        return torch.cat(
            [F.normalize(layers[i][:, 1:].float(), dim=-1) for i in [8, 12]], -1
        ).half()

    def score_map(x, bank):
        f = features(x)
        distance = 2 - (f @ bank).amax(-1).float()
        m = smooth(distance.view(1, 1, GRID, GRID))
        return (
            F.interpolate(m, size=32, mode="bilinear", align_corners=False)[0, 0]
            .cpu()
            .numpy()
        )

    def predict(path, bank, w, limit):
        m = score_map(inputs(read(path)[None]), bank)
        value = float(scores((m * w)[None])[0])
        print(
            json.dumps(
                {
                    "score": value,
                    "threshold": limit,
                    "decision": "reject" if value > limit else "pass",
                }
            )
        )

    for cat in [args.category] if args.category else CATS:
        d = OUT / cat
        bundle = d / f"reference-{SIDE}.pt"
        if args.inspect and bundle.exists():
            bank, w, limit = torch.load(bundle, weights_only=True, map_location="cpu")
            predict(args.inspect, bank.cuda(), w.numpy(), limit)
            return
        info = json.loads((d / "split.json").read_text())
        n = info["fit"]
        with ThreadPoolExecutor(3) as pool:
            paths = info["files"][: n + info["val"]] if args.inspect else info["files"]
            photos = pool.map(read, [ROOT / cat / p for p in paths])
            keep = (65536 if SIDE == 560 else 32768) // n
            g = torch.Generator(device="cuda").manual_seed(42)
            chunks = []
            for i in range(0, n, 6):
                batch = inputs(np.stack([next(photos) for _ in range(min(n - i, 6))]))
                f = features(batch)
                ids = (
                    torch.rand((len(batch), GRID**2), device="cuda", generator=g)
                    .topk(keep)
                    .indices
                )
                chunks.append(
                    f.gather(1, ids[:, :, None].expand(-1, -1, 768)).flatten(0, 1)
                )
            bank = torch.cat(chunks).T.contiguous()
            ms = []
            maps = []
            for photo in photos:
                x = inputs(photo[None])
                t = time.perf_counter()
                maps.append(score_map(x, bank))
                ms.append((time.perf_counter() - t) * 1000)
            w, limit = calibrate(np.stack(maps), info["val"])
            torch.save((bank.cpu(), torch.from_numpy(w), limit), bundle)
            if args.inspect:
                predict(args.inspect, bank, w, limit)
                return
            np.savez(
                d / ("large_gpu.npz" if SIDE == 560 else "dino_gpu.npz"),
                maps=maps,
                ms=ms,
            )
            print(cat, len(ms), np.median(ms), flush=True)


if __name__ == "__main__":
    main()
