"""Build a PatchCore memory per anonymous component and cache query maps."""

import hashlib

import numpy as np
import torch

from quality.cache import CATS
from quality.discovery import discover
from quality.stream_cache import DIR, records


def stream(split, seed=42):
    return np.random.default_rng(seed).permutation(np.flatnonzero(split))


def groups(x, ids, k=None):
    labels = discover(x[ids], k)
    return [ids[labels == j] for j in range(labels.max() + 1)]


def key(ids):
    return hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()[:20]


@torch.inference_mode()
def build(f, ids, q):
    rng = np.random.default_rng(42)
    idx = rng.choice(len(ids) * 1024, min(len(ids) * 1024, 49152), replace=False)
    a = torch.from_numpy(f[ids[idx // 1024], idx % 1024]).cuda()
    generator = torch.Generator(device="cuda").manual_seed(42)
    z = a.float() @ torch.randn(384, 64, generator=generator, device="cuda")
    norm = z.square().sum(1)
    selected = torch.zeros(1024, dtype=torch.long, device="cuda")
    nearest = torch.full_like(norm, float("inf"))
    for j in range(1, 1024):
        ref = z.index_select(0, selected[j - 1 : j])[0]
        nearest = torch.minimum(
            nearest, norm + ref.square().sum() - 2 * torch.mv(z, ref)
        )
        selected[j] = nearest.argmax()
    bank = a[selected].T.contiguous()
    np.save(DIR / (key(ids) + "_bank.npy"), bank.cpu().numpy())
    maps = []
    for chunk in q.split(32):
        x = chunk.cuda()
        maps.append(
            (4 - 2 * (x.flatten(0, 1) @ bank).amax(1)).reshape(-1, 32, 32).cpu().numpy()
        )
    np.save(DIR / (key(ids) + ".npy"), np.concatenate(maps))


def main(k=None):
    y, _, s = np.array(records()).T
    x = np.load(DIR / "global.npy")
    f = np.load(DIR / "patches.npy", mmap_mode="r")
    train = stream(s == "fit")
    q = torch.from_numpy(f[s != "fit"])
    for hide in ["none", *CATS]:
        banks = groups(x, train[y[train] != hide], k)
        print(hide, len(banks), flush=True)
        for ids in banks:
            if not (DIR / (key(ids) + ".npy")).exists():
                build(f, ids, q)
                print(len(ids), flush=True)


if __name__ == "__main__":
    import sys

    main(10 if "--fixed" in sys.argv else None)
