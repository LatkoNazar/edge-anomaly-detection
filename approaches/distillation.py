import zipfile

import torch
from torch import nn


def teacher(file):
    net = nn.Sequential(
        nn.Conv2d(3, 128, 4),
        nn.AvgPool2d(2),
        nn.ReLU(),
        nn.Conv2d(128, 256, 4),
        nn.AvgPool2d(2),
        nn.ReLU(),
        nn.Conv2d(256, 256, 3),
        nn.ReLU(),
        nn.Conv2d(256, 384, 4),
    )
    with zipfile.ZipFile(file) as z:
        state = torch.load(
            z.open("efficientad_pretrained_weights/pretrained_teacher_small.pth"),
            map_location="cpu",
            weights_only=True,
        )
    for i, j in enumerate([0, 3, 6, 8], 1):
        net[j].load_state_dict(
            {key: state[f"conv{i}.{key}"] for key in ("weight", "bias")}
        )
    return net.eval().requires_grad_(False)


class Distillation(nn.Module):
    def __init__(self, teacher, targets, efficient):
        super().__init__()
        self.teacher = teacher
        self.efficient = efficient
        self.register_buffer("mu", targets.mean((0, 2, 3), keepdim=True))
        self.register_buffer(
            "std", targets.std((0, 2, 3), keepdim=True).clamp_min(0.01)
        )
        self.student = nn.Sequential(
            nn.Conv2d(3, 32, 4),
            nn.AvgPool2d(2),
            nn.ReLU(),
            nn.Conv2d(32, 48, 4),
            nn.AvgPool2d(2),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 96, 4),
            nn.ReLU(),
            nn.Conv2d(96, 768 if efficient else 384, 1),
        )
        if efficient:
            self.ae = nn.Sequential(
                nn.Conv2d(3, 16, 4, 2, 1),
                nn.ReLU(),
                nn.Conv2d(16, 32, 4, 2, 1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 4, 2, 1),
                nn.ReLU(),
                nn.Conv2d(64, 64, 4, 2, 1),
                nn.ReLU(),
                nn.Conv2d(64, 64, 6),
                nn.ReLU(),
                nn.ConvTranspose2d(64, 64, 4),
                nn.ReLU(),
                nn.ConvTranspose2d(64, 64, 4, 2, 1),
                nn.ReLU(),
                nn.ConvTranspose2d(64, 64, 4, 2, 1),
                nn.ReLU(),
                nn.Conv2d(64, 384, 1),
            )
        self.register_buffer("scales", torch.ones(2))

    def errors(self, x, t):
        s = self.student(x)
        d = (s[:, :384] - t).square()
        if not self.efficient:
            return d, None, None
        a = self.ae(x)
        return d, (a - s[:, 384:]).square(), (a - t).square()

    def maps(self, x, t):
        d, b, _ = self.errors(x, t)
        local = d.mean(1, keepdim=True)
        if b is None:
            return local
        return torch.cat([local, b.mean(1, keepdim=True)], 1)

    def forward(self, x):
        maps = self.maps(x, (self.teacher(x) - self.mu) / self.std)
        return (maps / self.scales[: maps.size(1)].view(1, -1, 1, 1)).mean(
            1, keepdim=True
        )


def fit(net, x, t, epochs):
    t = (t - net.mu) / net.std
    opt = torch.optim.Adam(
        net.student.parameters()
        if not net.efficient
        else list(net.student.parameters()) + list(net.ae.parameters()),
        lr=0.002,
    )
    for epoch in range(epochs):
        for ids in torch.randperm(len(x)).split(8):
            d, b, c = net.errors(x[ids], t[ids])
            loss = (
                d.mean()
                if b is None
                else d.flatten().topk(max(1, d.numel() // 100)).values.mean()
                + b.mean()
                + c.mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch + 1, loss.item(), flush=True)
    with torch.no_grad():
        maps = torch.cat([net.maps(a, b) for a, b in zip(x.split(8), t.split(8))])
        net.scales[: maps.size(1)] = torch.quantile(
            maps.transpose(0, 1).flatten(1), 0.99, dim=1
        ).clamp_min(1e-6)
    return net.eval()
