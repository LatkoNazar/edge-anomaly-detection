import json
import sys
import time

import numpy as np
import torch

from quality.cache import CATS, OUT
from quality.models import Detector, Retrieval, encoder, fit, inputs, select
from train import export


def train(cat):
    start = time.time()
    d = OUT / cat
    count = json.loads((d / "split.json").read_text())["fit"]
    x = inputs(np.load(d / "rgb.npy")[:count]).cuda()
    teacher = encoder().cuda()
    features = torch.cat([teacher(b).half() for b in x.split(8)])
    bank = select(features)
    print(cat, "bank", time.time() - start, flush=True)
    net = Retrieval(teacher, bank).eval()
    export(net.cpu(), x[:1].cpu(), d / "patchcore.onnx")
    torch.save(net.bank, d / "patchcore.pt")
    for name in ["student_teacher", "efficientad"]:
        args = fit(x, features, name == "efficientad")
        net = Detector(teacher, *args).eval().cpu()
        torch.save(
            {k: v for k, v in net.state_dict().items() if not k.startswith("encoder.")},
            d / (name + ".pt"),
        )
        export(net, x[:1].cpu(), d / (name + ".onnx"))
        print(cat, name, time.time() - start, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for cat in sys.argv[1:] or CATS:
        train(cat)
