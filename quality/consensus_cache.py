"""Extract independent per-bank distances. Fold evaluation excludes unseen columns."""

import json

import numpy as np
import torch
from torch.nn.functional import normalize

from quality.cache import CATS, OUT
from quality.models import descriptors, encoder, inputs

DEST = OUT / "consensus"


def foreground(x):
    # Border colour as a proxy for a plain belt. Keep whole frame if too little remains.
    y = x.reshape(-1, 32, 8, 32, 8, 3).mean((2, 4))
    edge = np.concatenate([y[:, 0], y[:, -1], y[:, :, 0], y[:, :, -1]], 1)
    delta = np.linalg.norm(y - np.median(edge, axis=1)[:, None, None], axis=-1)
    mask = (delta > 40).reshape(len(y), -1)
    mask[mask.sum(1) < 103] = True
    return mask


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True)
    model = encoder().cuda()
    queries = []
    masks = []
    banks = {}
    prototypes = {}
    for cat in CATS:
        d = OUT / cat
        n = json.loads((d / "split.json").read_text())["fit"]
        x = np.load(d / "rgb.npy")
        f = torch.cat(
            [
                descriptors(model(inputs(x[i : i + 16]).cuda())).half()
                for i in range(0, len(x), 16)
            ]
        )
        queries.append(f[n:].cpu())
        masks.append(foreground(x[n:]))

        def add(key, bank, proto):
            banks.setdefault(key, []).append(bank.contiguous())
            prototypes.setdefault(key, []).append(proto)

        proto = f[:n].float().mean((0, 1))
        add(
            "coreset",
            torch.load(
                d / "patchcore.pt", weights_only=True, map_location="cuda"
            ).half(),
            proto,
        )
        for seed in [42, 43, 44]:
            rng = np.random.default_rng(seed)
            order = rng.permutation(n)
            for shots in [1, 5, n]:
                ref = f[order[:shots]]
                idx = rng.choice(shots * 1024, 1024, replace=False)
                add(
                    f"{'all' if shots == n else shots}_{seed}",
                    ref.flatten(0, 1)[idx].T,
                    ref.float().mean((0, 1)),
                )
        print(cat, n, flush=True)
    np.save(DEST / "mask.npy", np.concatenate(masks))
    q = torch.cat(queries)
    del queries
    g = normalize(torch.cat([part.float().mean(1) for part in q.split(32)]), dim=1)
    for key, bs in banks.items():
        p = normalize(torch.stack(prototypes[key]).cpu(), dim=1)
        np.save(DEST / (key + "_global.npy"), (1 - g @ p.T).numpy())
        rows = []
        for batch in q.split(32):
            a = batch.cuda().flatten(0, 1)
            rows.append(
                torch.stack(
                    [(4 - 2 * (a @ b).amax(1)).reshape(len(batch), -1) for b in bs], 1
                ).cpu()
            )
        np.save(DEST / (key + ".npy"), torch.cat(rows).numpy())
        print(key, flush=True)


if __name__ == "__main__":
    main()
