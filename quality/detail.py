"""High-detail PatchCore. Per-output symmetric INT8 storage, CUDA half inference."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from quality.cache import CATS, OUT, ROOT
from quality.models import descriptors, encoder, inputs


def read(path, cat):
    with Image.open(path) as src:
        return detail_view(src.convert("RGB"), cat)


def detail_view(im, cat, output_size=None, geometry=None):
    if geometry is not None:
        geometry.update(center=[0.5, 0.5], angle=0, fraction=1)
    if cat == "screw":
        lum = np.asarray(im.convert("L").resize((160, 160)))
        y, x = np.where(lum < 150)
        if len(x) > 20:
            u = np.array([x, y], float) - [[x.mean()], [y.mean()]]
            axis = np.linalg.eigh(u @ u.T)[1][:, -1]
            a, b = np.array([axis, [-axis[1], axis[0]]]) @ u
            lo, hi = np.percentile(a, [1, 99])
            center = np.array([x.mean(), y.mean()]) + axis * ((lo + hi) / 2)
            if b[a < lo + 24].std() > b[a > hi - 24].std():
                axis = -axis
            center = tuple(center * np.array(im.size) / 160)
            if geometry is not None:
                geometry.update(
                    center=list(center / np.array(im.size)),
                    angle=float(np.arctan2(axis[1], axis[0])),
                )
            im = im.rotate(
                float(np.degrees(np.arctan2(axis[1], axis[0]))),
                Image.Resampling.BILINEAR,
                center=center,
                translate=(im.width / 2 - center[0], im.height / 2 - center[1]),
                fillcolor=(210,) * 3,
            )
        if geometry is not None:
            geometry["fraction"] = 1 - 2 * (im.height // 3) / im.height
        im = im.crop((0, im.height // 3, im.width, im.height - im.height // 3))
        size = (960, 320)
    elif cat == "capsule":
        if geometry is not None:
            geometry["fraction"] = 1 - 2 * (im.height // 5) / im.height
        im = im.crop((0, im.height // 5, im.width, im.height - im.height // 5))
        size = (800, 480)
    else:
        size = (640, 640)
    return np.asarray(im.resize(output_size or size, Image.Resampling.BILINEAR))


def pack(net):
    state = {}
    for k, v in net.state_dict().items():
        if v.ndim == 4:
            scale = v.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-8) / 127
            state[k] = (torch.round(v / scale).char(), scale)
        else:
            state[k] = v
    return state


def load(state, device="cuda", dtype=torch.float16):
    from torchvision.models import resnet18

    from quality.models import Encoder

    net = Encoder(resnet18(weights=None))
    net.load_state_dict(
        {k: v[0] * v[1] if isinstance(v, tuple) else v for k, v in state.items()}
    )
    return net.eval().to(device=device, dtype=dtype)


def feature(net, x):
    net.grid = tuple(i // 8 for i in x.shape[-2:])
    weight = next(net.parameters())
    return descriptors(net(x.to(weight.device).to(weight.dtype)))


def score(net, bank, x):
    f = feature(net, x)
    d = torch.cat([(q @ bank).amax(-1) for q in f.split(1024, dim=1)], 1)
    return (2 - d.float()).view(-1, 1, *net.grid)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    state = pack(encoder())
    net = load(state)
    for cat in CATS:
        d = OUT / cat
        info = json.loads((d / "split.json").read_text())
        n = info["fit"]
        g = torch.Generator(device="cuda").manual_seed(42)
        with ThreadPoolExecutor(4) as pool:
            it = pool.map(lambda p, cat=cat: read(ROOT / cat / p, cat), info["files"])
            chunks = []
            for i in range(0, n, 6):
                f = feature(
                    net, inputs(np.stack([next(it) for _ in range(min(6, n - i))]))
                )
                ids = (
                    torch.rand(f.shape[:2], device="cuda", generator=g)
                    .topk(28672 // n)
                    .indices
                )
                chunks.append(
                    f.gather(1, ids[:, :, None].expand(-1, -1, 384)).flatten(0, 1)
                )
            quant = (torch.cat(chunks).float() * 127).round().char().cpu()
            bank = unpack(quant)
            torch.save((state, quant), d / "detail.pt")
            maps = []
            ms = []
            for i, im in enumerate(it):
                x = inputs(im[None])
                if not i:
                    for _ in range(5):
                        score(net, bank, x)
                    torch.cuda.synchronize()
                t = time.perf_counter()
                maps.append(score(net, bank, x)[0, 0].cpu().numpy())
                ms.append((time.perf_counter() - t) * 1000)
            np.savez(d / "detail.npz", maps=maps, ms=ms)
            print(cat, np.median(ms), flush=True)


def unpack(q, device="cuda", dtype=torch.float16):
    return (
        torch.cat(
            [
                F.normalize(x.float(), dim=1)
                for x in q.to(device).split([128, 256], dim=1)
            ],
            1,
        )
        .to(dtype)
        .T.contiguous()
    )


if __name__ == "__main__":
    main()
