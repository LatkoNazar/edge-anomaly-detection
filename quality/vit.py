"""Two-view DINOv2-S/14 with weight-only INT8 storage and FP16 compute."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import Dinov2Config, Dinov2Model

from quality.cache import CATS, OUT, ROOT
from quality.detail import detail_view
from quality.models import inputs, smooth
from quality.reference import MODEL, fetch

WEIGHTS = OUT / "vit-int8.pt"


def quantize(x, dims):
    scale = x.float().abs().amax(dims, keepdim=True).clamp_min(1e-7) / 127
    return (x.float() / scale).round().char().cpu(), scale.cpu()


def restore(pair):
    q, scale = pair
    return q.float() * scale


def pack():
    fetch()
    m = Dinov2Model.from_pretrained(MODEL, local_files_only=True)
    params = {
        k: quantize(v, tuple(range(1, v.ndim)))
        if v.ndim in (2, 4) and k.endswith(".weight")
        else v.half()
        for k, v in m.state_dict().items()
    }
    torch.save((json.loads((MODEL / "config.json").read_text()), params), WEIGHTS)


def load(path=WEIGHTS):
    cfg, params = torch.load(path, weights_only=True, map_location="cpu")
    m = Dinov2Model(Dinov2Config(**cfg))
    m.load_state_dict(
        {k: restore(v) if isinstance(v, tuple) else v for k, v in params.items()}
    )
    return m.eval().cuda().half()


def views(path, cat):
    with Image.open(path) as src:
        im = src.convert("RGB")
    return prepare(im, cat)


def prepare(im, cat):
    size = {"screw": (1008, 336), "capsule": (840, 504)}.get(cat, (672, 672))
    return detail_view(im, cat, size), np.asarray(
        im.resize((448, 448), Image.Resampling.BILINEAR)
    )


def features(model, x):
    z = model(x.cuda().half(), output_hidden_states=True).hidden_states
    return torch.cat(
        [F.normalize(z[i][:, 1:].float(), dim=-1) for i in (8, 12)], -1
    ).half()


def bank(pair):
    return (
        torch.cat([F.normalize(x, dim=1) for x in restore(pair).cuda().chunk(2, 1)], 1)
        .half()
        .T.contiguous()
    )


def predict(model, banks, xs):
    maps = []
    for x, b in zip(xs, banks, strict=True):
        f = features(model, x)
        h, w = x.shape[-2:]
        d = 2 - (f @ b).amax(-1).float()
        maps.append(smooth(d.view(1, 1, h // 14, w // 14))[0, 0].cpu().numpy())
    return maps


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if not args.resume or not WEIGHTS.exists():
        pack()
    model = load()
    for cat in CATS:
        d = OUT / cat
        if args.resume and (d / "vit.npz").exists():
            continue
        info = json.loads((d / "split.json").read_text())
        n = info["fit"]
        g = torch.Generator(device="cuda").manual_seed(42)
        with ThreadPoolExecutor(3) as pool:
            frames = pool.map(
                lambda path, cat=cat: views(ROOT / cat / path, cat), info["files"]
            )
            chunks = [[], []]
            for i in range(0, n, 4):
                batch = [next(frames) for _ in range(min(4, n - i))]
                for j, images in enumerate(zip(*batch)):
                    f = features(model, inputs(np.stack(images)))
                    keep = (32768, 16384)[j] // n
                    ids = (
                        torch.rand(f.shape[:2], generator=g, device="cuda")
                        .topk(keep)
                        .indices
                    )
                    chunks[j].append(
                        f.gather(1, ids[:, :, None].expand(-1, -1, 768)).flatten(0, 1)
                    )
            packed = [quantize(torch.cat(items), 1) for items in chunks]
            torch.save(packed, d / "vit.pt")
            banks = [bank(q) for q in packed]
            ms = []
            a = []
            b = []
            for images in frames:
                xs = [inputs(im[None]) for im in images]
                if not ms:
                    for _ in range(5):
                        predict(model, banks, xs)
                start = time.perf_counter()
                u, v = predict(model, banks, xs)
                ms.append(1000 * (time.perf_counter() - start))
                a.append(u)
                b.append(v)
            np.savez(d / "vit.npz", a=a, b=b, ms=ms)
            print(cat, len(ms), np.median(ms), flush=True)


if __name__ == "__main__":
    main()
