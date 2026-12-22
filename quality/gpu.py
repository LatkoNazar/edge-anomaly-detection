"""Measure batch-one FP32 on CUDA and verify against the CPU graphs."""

import json
import time

import numpy as np
import torch

from quality.cache import CATS, OUT
from quality.models import Detector, Retrieval, Student, encoder, inputs


def restore(cat, name):
    data = torch.load(OUT / cat / (name + ".pt"), map_location="cpu", weights_only=True)
    if name == "patchcore":
        return Retrieval(encoder(), data)
    net = Detector(
        encoder(),
        Student(name == "efficientad"),
        data["mu"],
        data["std"],
        data["scale"],
    )
    missing, unexpected = net.load_state_dict(data, strict=False)
    assert all(k.startswith("encoder.") for k in missing) and not unexpected
    return net


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for cat in CATS:
        d = OUT / cat
        info = json.loads((d / "split.json").read_text())
        xs = inputs(np.load(d / "rgb.npy")[info["fit"] :])
        for name in ["student_teacher", "efficientad", "patchcore"]:
            net = restore(cat, name).cuda().eval()
            for _ in range(8):
                net(xs[:1].cuda())
            torch.cuda.synchronize()
            times = []
            maps = []
            for x in xs:
                start = time.perf_counter()
                maps.append(net(x[None].cuda())[0, 0].cpu().numpy())
                times.append(1000 * (time.perf_counter() - start))
            np.savez(d / (name + "_gpu.npz"), ms=times, maps=maps)
            print(cat, name, np.median(times), flush=True)


if __name__ == "__main__":
    main()
