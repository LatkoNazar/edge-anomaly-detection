"""Higher-resolution variants with a common ImageNet feature extractor."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from approaches.patchcore import PatchCore


def encoder(grid=32):
    backbone = resnet18(weights=None)
    backbone.load_state_dict(
        torch.load("artifacts/resnet.pth", map_location="cpu", weights_only=True)
    )
    net = Encoder(backbone).eval().requires_grad_(False)
    net.grid = grid
    return net


class Encoder(PatchCore):
    def forward(self, x):
        a = self.low(x)
        b = self.high(a)

        def pool(z):
            return F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)

        return torch.cat(
            [
                pool(a),
                F.interpolate(
                    pool(b),
                    size=self.grid
                    if isinstance(self.grid, tuple)
                    else (self.grid, self.grid),
                    mode="bilinear",
                    align_corners=False,
                ),
            ],
            1,
        )


def conv(i, o, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()
    )


class Student(nn.Module):
    def __init__(self, efficient):
        super().__init__()
        self.efficient = efficient
        self.body = nn.Sequential(
            conv(3, 24, 2),
            conv(24, 48, 2),
            conv(48, 96, 2),
            conv(96, 96),
            conv(96, 96),
            nn.Conv2d(96, 768 if efficient else 384, 1),
        )
        if efficient:
            self.ae = nn.Sequential(
                conv(3, 16, 2),
                conv(16, 32, 2),
                conv(32, 48, 2),
                conv(48, 64, 2),
                conv(64, 64, 2),
                conv(64, 32, 2),
                nn.Upsample(scale_factor=2),
                conv(32, 64),
                nn.Upsample(scale_factor=2),
                conv(64, 64),
                nn.Upsample(scale_factor=2),
                conv(64, 64),
                nn.Conv2d(64, 384, 1),
            )

    def forward(self, x, t):
        y = self.body(x)
        local = (t - y[:, :384]).square().mean(1, keepdim=True)
        if not self.efficient:
            return local
        a = self.ae(x)
        global_map = (y[:, 384:] - a).square().mean(1, keepdim=True)
        if self.training:
            return local, global_map, (a - t).square().mean()
        return torch.cat([local, global_map], 1)


def smooth(m):
    return F.avg_pool2d(m, 3, 1, 1, count_include_pad=False)


class Detector(nn.Module):
    def __init__(self, backbone, student, mu, std, scale):
        super().__init__()
        self.encoder = backbone
        self.student = student
        self.register_buffer("mu", mu)
        self.register_buffer("std", std)
        self.register_buffer("scale", scale)

    def forward(self, x):
        t = (self.encoder(x) - self.mu) / self.std
        return smooth((self.student(x, t) / self.scale).mean(1, keepdim=True))


def descriptors(f):
    a, b = f[:, :128], f[:, 128:]
    return (
        torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)
        .flatten(2)
        .transpose(1, 2)
    )


class Retrieval(nn.Module):
    def __init__(self, backbone, bank):
        super().__init__()
        self.encoder = backbone
        self.register_buffer("bank", bank)

    def forward(self, x):
        f = descriptors(self.encoder(x))
        d = 4 - 2 * (f @ self.bank).amax(-1)
        return smooth(
            d.clamp_min(0).reshape(-1, 1, self.encoder.grid, self.encoder.grid)
        )


@torch.no_grad()
def select(f):
    pool = descriptors(f.float()).flatten(0, 1)
    g = torch.Generator(device=pool.device).manual_seed(42)
    subset = pool[torch.randperm(len(pool), generator=g, device=pool.device)[:49152]]
    z = subset @ torch.randn(384, 64, generator=g, device=pool.device)
    norm = z.square().sum(1)
    nearest = torch.full_like(norm, float("inf"))
    ids = torch.zeros(1024, dtype=torch.long, device=pool.device)
    for j in range(1, len(ids)):
        ref = torch.index_select(z, 0, ids[j - 1 : j])
        nearest = torch.minimum(
            nearest, norm + ref.square().sum() - 2 * torch.mv(z, ref[0])
        )
        ids[j] = nearest.argmax()
    return subset[ids].T.contiguous()


def inputs(x):
    y = (
        torch.from_numpy(x if x.flags.writeable else x.copy())
        .permute(0, 3, 1, 2)
        .float()
        / 255
    )
    return (
        (y - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    ).contiguous()


def fit(x, features, efficient):
    torch.manual_seed(42)
    student = Student(efficient).cuda().to(memory_format=torch.channels_last)
    mu = features.float().mean((0, 2, 3), keepdim=True)
    std = features.float().std((0, 2, 3), keepdim=True).clamp_min(0.05)
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.002)
    steps = 320
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0001
    )
    for i in range(steps):
        ids = torch.randint(len(x), (8,), device=x.device)
        batch = x[ids].contiguous(memory_format=torch.channels_last)
        target = (features[ids].float() - mu) / std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            err = student(batch, target)
            if efficient:
                local, global_map, rec = err
                loss = (
                    local.mean()
                    + 0.25 * local.flatten().topk(410).values.mean()
                    + rec
                    + global_map.mean()
                )
            else:
                loss = err.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    student.eval()
    with torch.no_grad():
        maps = torch.cat(
            [
                student(a, (b.float() - mu) / std)
                for a, b in zip(x.split(8), features.split(8))
            ]
        )
        scale = maps.mean((0, 2, 3), keepdim=True).clamp_min(1e-6)
    return student, mu, std, scale
