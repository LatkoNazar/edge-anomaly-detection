"""Cache independent descriptors without product-specific training."""

import json

import numpy as np
import torch

from quality.cache import CATS, OUT
from quality.models import descriptors, encoder, inputs

DIR = OUT / "stream"


def records():
    rows = []
    for c in CATS:
        info = json.loads((OUT / c / "split.json").read_text())
        for i, p in enumerate(info["files"]):
            split = (
                "fit"
                if i < info["fit"]
                else "val"
                if i < info["fit"] + info["val"]
                else "test"
            )
            rows.append((c, p, split))
    return rows


@torch.inference_mode()
def main():
    DIR.mkdir(exist_ok=True)
    net = encoder().cuda()
    patches = np.lib.format.open_memmap(
        DIR / "patches.npy",
        mode="w+",
        dtype="float16",
        shape=(len(records()), 1024, 384),
    )
    k = 0
    for c in CATS:
        x = np.load(OUT / c / "rgb.npy")
        for i in range(0, len(x), 16):
            a = descriptors(net(inputs(x[i : i + 16]).cuda())).half().cpu().numpy()
            patches[k : k + len(a)] = a
            k += len(a)
        print(k, flush=True)
    patches.flush()
    np.save(DIR / "global.npy", patches.mean(1, dtype=np.float32))


if __name__ == "__main__":
    main()
