"""Add a second, wider view with the very same weight-only quantized CNN."""

import json
import time

import numpy as np
import torch

from quality.cache import CATS, OUT
from quality.detail import load, score, unpack
from quality.models import inputs


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    for cat in CATS:
        d = OUT / cat
        state, _ = torch.load(d / "detail.pt", map_location="cpu", weights_only=True)
        net = load(state)
        quant = (
            (
                torch.load(d / "patchcore.pt", map_location="cpu", weights_only=True)
                .T.contiguous()
                .float()
                * 127
            )
            .round()
            .char()
        )
        torch.save(quant, d / "context.pt")
        bank = unpack(quant)
        n = json.loads((d / "split.json").read_text())["fit"]
        x = inputs(np.load(d / "rgb.npy", mmap_mode="r")[n:])
        for _ in range(5):
            score(net, bank, x[:1])
        torch.cuda.synchronize()
        maps = []
        ms = []
        for a in x.split(1):
            t = time.perf_counter()
            maps.append(score(net, bank, a)[0, 0].cpu().numpy())
            ms.append((time.perf_counter() - t) * 1000)
        np.savez(d / "context.npz", maps=maps, ms=ms)
        print(cat, np.median(ms), flush=True)


if __name__ == "__main__":
    main()
