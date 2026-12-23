"""Auxiliary CNN trained exclusively on synthetic faults on fit normals."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F

from quality.cache import CATS, OUT
from quality.models import Retrieval, encoder, inputs

LABELS = ["scratch / cut", "spot / hole", "surface change", "shape / assembly"]
TYPES = [
    "crack scratch cut scratch_head scratch_neck gray_stroke",
    "contamination metal_contamination hole poke glue glue_strip oil liquid",
    "color faulty_imprint print rough fabric_interior",
    "broken_large broken_small missing_cable cable_swap missing_wire bent_wire squeeze bent broken thread fold flip pill_type thread_top thread_side manipulated_front bent_lead cut_lead damaged_case misplaced broken_teeth squeezed_teeth fabric_border split_teeth",
]
FAMILY = {name: i for i, s in enumerate(TYPES) for name in s.split()}
FAMILY.update(cut_inner_insulation=0, cut_outer_insulation=0)
MODEL = Path("artifacts/family.onnx")


def fault(rgb, k, rng):
    y, x = rng.integers(50, 206, 2).tolist()
    radius = int(rng.integers(8, 37))
    color = int(rng.integers(2)) * 255
    mask = Image.new("L", (256, 256))
    draw = ImageDraw.Draw(mask)
    a = rng.uniform(0, math.pi)
    if k == 0:
        dx, dy = int(radius * 2 * math.cos(a)), int(radius * 2 * math.sin(a))
        draw.line(
            [(x - dx, y - dy), (x + int(rng.integers(-6, 7)), y), (x + dx, y + dy)],
            255,
            int(rng.integers(2, 7)),
        )
        other = np.full_like(rgb, color)
    elif k == 1:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        other = (
            np.full_like(rgb, color) if rng.random() < 0.5 else rng.integers(0, 256, 3)
        )
    elif k == 2:
        radius += 20
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        other = np.clip(rgb.astype(float) + rng.uniform(-125, 125, (1, 1, 3)), 0, 255)
    else:
        radius += 8
        draw.rectangle((x - radius, y - radius, x + radius, y + radius), fill=255)
        other = np.roll(rgb, tuple(rng.integers(-65, 65, 2)), axis=(0, 1))
    alpha = np.asarray(mask)[:, :, None] * (rng.uniform(0.4, 1) / 255)
    return (rgb * (1 - alpha) + other * alpha).astype("uint8")


def network():
    layers = []
    for i, o in [(4, 16), (16, 24), (24, 32), (32, 48)]:
        layers.extend(
            [nn.Conv2d(i, o, 3, 2, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
        )
    return nn.Sequential(
        *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 4)
    )


def prepare(x, m):
    rgb = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
    heat = F.interpolate(
        m / m.amax((2, 3), keepdim=True).clamp_min(1e-7),
        size=128,
        mode="bilinear",
        align_corners=False,
    )
    return torch.cat([rgb, heat], 1)


def main():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    net = network().cuda()
    feats = []
    truth = []
    backbone = encoder().cuda().eval()
    for cat in CATS:
        d = OUT / cat
        n = json.loads((d / "split.json").read_text())["fit"]
        x = np.load(d / "rgb.npy", mmap_mode="r")[:n]
        retriever = (
            Retrieval(
                backbone,
                torch.load(d / "patchcore.pt", map_location="cuda", weights_only=True),
            )
            .eval()
            .cuda()
        )
        for _ in range(16):
            labels = np.arange(16) % 4
            batch = inputs(
                np.stack([fault(x[rng.integers(n)], k, rng) for k in labels])
            ).cuda()
            with torch.no_grad():
                feats.append(prepare(batch, retriever(batch)).half().cpu())
            truth.extend(labels)
        print(cat, flush=True)
    X = torch.cat(feats)
    Y = torch.tensor(truth, dtype=torch.long)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    for epoch in range(20):
        correct = 0
        for ids in torch.randperm(len(X)).split(64):
            opt.zero_grad()
            out = net(X[ids].cuda().float())
            loss = F.cross_entropy(out, Y[ids].cuda())
            loss.backward()
            opt.step()
            correct += int((out.argmax(1).cpu() == Y[ids]).sum())
        scheduler.step()
        print(epoch, correct / len(X), flush=True)
    torch.onnx.export(
        nn.Sequential(net.cpu().eval(), nn.Softmax(1)).eval(),
        X[:1].float(),
        MODEL,
        input_names=["image"],
        output_names=["prob"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    main()
