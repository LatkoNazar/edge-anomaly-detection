"""Bounded CUDA search for single-frame PatchCore Dual inspection."""

import torch
from torch.nn import functional as F

from quality.detail import feature, score
from quality.dual import combine
from quality.fast import partition


def grouped_max(queries, cells, centers, probes, width=64):
    """Pack assignments into fixed-size tiles without synchronizing counts to CPU."""
    n = len(queries)
    device = queries.device

    def arange(size):
        return torch.arange(size, device=device, dtype=torch.int32)

    ids = (queries @ centers).topk(probes, dim=1, sorted=False).indices.flatten().int()
    sorted_ids, order = ids.sort()
    groups = len(cells)
    edges = torch.searchsorted(sorted_ids, arange(groups + 1), out_int32=True)
    # One extra tile per group absorbs rounding. Empty groups also get
    # padding. Mask all spare rows before the final scatter reduction.
    starts = edges // width + arange(groups + 1)
    slots = arange(n * probes // width + groups)
    group = torch.searchsorted(starts[1:], slots, right=True, out_int32=True)
    base = (slots - starts[group]) * width + edges[group]
    at = base[:, None] + arange(width)
    patches = order[at.clamp_max(len(order) - 1)] // probes
    values = torch.bmm(queries[patches], cells[group].transpose(1, 2)).amax(2)
    values.masked_fill_(at >= edges[group + 1, None], -torch.inf)
    out = queries.new_full((n,), -torch.inf)
    return out.scatter_reduce_(0, patches.flatten(), values.flatten(), reduce="amax")


class Live:
    def __init__(self, engine, probes=12):
        self.net = engine.model
        self.full = engine.detail.T.contiguous().T
        self.context = engine.context
        self.probes = probes
        self.params = engine.params
        self.limit = engine.limit
        self.rechecked = False
        device = self.full.device
        ids = partition(self.full.T.float().cpu())
        self.cells = self.full.T[ids.to(device)]
        self.centers = (
            F.normalize(self.cells.float().mean(1), dim=1).T.contiguous().half()
        )
        self.weights = torch.as_tensor(engine.params[0], device=device)
        self.offsets = torch.tensor(
            [i * self.weights.size(1) + j for i in (-1, 0, 1) for j in (-1, 0, 1)],
            device=device,
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)

    def rgb(self, raw, h, w):
        pixels = (
            torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            .to(self.full.device)
            .view(-1, 3)
        )
        batch = ((pixels.float() / 255 - self.mean) / self.std).half()

        def view(t, height, width):
            return t.view(1, height, width, 3).permute(0, 3, 1, 2).contiguous()

        return self.run(view(batch[: h * w], h, w), view(batch[h * w :], 256, 256))

    def run(self, x, y):
        f = feature(self.net, x)[0].contiguous()
        h, w = self.net.grid
        best = grouped_max(f, self.cells, self.centers, self.probes)
        weighted = (
            F.avg_pool2d((2 - best.float()).view(1, h, w), 3, 1, 1)[0] * self.weights
        )
        peaks = weighted.flatten().topk(32).indices
        neighborhood = (peaks[:, None] + self.offsets).flatten().clamp(0, len(f) - 1)
        exact = (f[neighborhood] @ self.full).amax(1)
        best.scatter_reduce_(0, neighborhood, exact, reduce="amax")
        a = (2 - best.float()).view(1, h, w)
        b = score(self.net, self.context, y)[:, 0]
        a, b = a.cpu().numpy(), b.cpu().numpy()
        # Top-k approximation can move either side of the decision limit,
        # particularly for textures normalized by their global map median.
        # Retain the full-context result and reuse the detail descriptors.
        value = float(combine(a, b, *self.params)[0])
        self.rechecked = abs(value - self.limit) <= 0.05 * self.limit
        if self.rechecked:
            dots = torch.cat([(q @ self.full).amax(-1) for q in f.split(1024)])
            a = (2 - dots.float()).view(1, h, w).cpu().numpy()
        return a, b
