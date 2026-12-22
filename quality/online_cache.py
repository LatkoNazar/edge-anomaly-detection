"""DINOv2 descriptors for incremental memory, one frozen pass per photo."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from quality import reference
from quality.cache import OUT, ROOT
from quality.models import inputs
from quality.stream_cache import records

DEST = OUT / "online"


@torch.inference_mode()
def main():
    reference.SIDE = 560
    reference.fetch()
    DEST.mkdir(exist_ok=True)
    model = (
        reference.Dinov2Model.from_pretrained(reference.MODEL, local_files_only=True)
        .eval()
        .half()
        .cuda()
    )
    rows = records()
    for part in ("fit", "query"):
        ids = [i for i, r in enumerate(rows) if (r[2] == "fit") == (part == "fit")]
        # RNG is chunk-local so interrupted runs resume deterministically.
        with ThreadPoolExecutor(4) as pool:
            for start in range(0, len(ids), 24):
                path = DEST / f"{part}{start}.npz"
                if path.exists():
                    continue
                idx = ids[start : start + 24]
                x = inputs(
                    np.stack(
                        list(
                            pool.map(
                                reference.read,
                                [ROOT / rows[i][0] / rows[i][1] for i in idx],
                            )
                        )
                    )
                )
                features = []
                for batch in x.split(6):
                    layers = model(
                        batch.cuda().half(), output_hidden_states=True
                    ).hidden_states
                    features.append(
                        torch.cat(
                            [
                                F.normalize(layers[i][:, 1:].float(), dim=-1)
                                for i in (8, 12)
                            ],
                            -1,
                        ).half()
                    )
                f = torch.cat(features)
                desc = f.float().mean(1).cpu().numpy()
                if part == "fit":
                    rng = np.random.default_rng(42 + start)
                    pick = np.stack([rng.choice(1600, 256, replace=False) for _ in idx])
                    f = f[torch.arange(len(idx))[:, None], pick]
                np.savez(path, ids=idx, desc=desc, patch=f.cpu().numpy())
                if start % 240 == 0:
                    print(part, start, flush=True)


if __name__ == "__main__":
    main()
