import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


class PatchCore(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.low = nn.Sequential(*list(backbone.children())[:6])
        self.high = backbone.layer3

    def features(self, x):
        a = self.low(x)
        b = self.high(a)
        pooled = F.avg_pool2d(a, 3, 1, 1)
        up = F.interpolate(
            F.avg_pool2d(b, 3, 1, 1),
            size=a.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return torch.cat([pooled, up], 1).permute(0, 2, 3, 1).flatten(1, 2)

    def forward(self, x):
        f = self.features(x)
        dist = (
            f.square().sum(-1, keepdim=True)
            + self.bank.square().sum(-1)
            - 2 * (f @ self.bank.T)
        )
        return dist.amin(-1).clamp_min(0).sqrt().reshape(-1, 1, 12, 12)


@torch.no_grad()
def build(path, x):
    backbone = resnet18(weights=None)
    backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    net = PatchCore(backbone).eval()
    feats = torch.cat([net.features(b) for b in x.split(8)]).flatten(0, 1)
    z = feats @ torch.randn(feats.size(1), 32)
    nearest = torch.full((len(z),), float("inf"))
    idx = 0
    selected = []
    for _ in range(256):
        selected.append(idx)
        nearest = torch.minimum(nearest, (z - z[idx]).square().sum(1))
        idx = int(nearest.argmax())
    net.register_buffer("bank", feats[selected])
    return net
