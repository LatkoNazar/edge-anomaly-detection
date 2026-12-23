"""Two-scale CPU fallback. Index the released INT8 bank without changing training."""

import torch
from torch import nn
from torch.nn import functional as F

from quality.detail import feature


def fold(module):
    """Fold evaluation batch normalization into the preceding convolution."""
    name, prev = None, None
    for k, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d) and isinstance(prev, nn.Conv2d):
            setattr(module, name, torch.nn.utils.fusion.fuse_conv_bn_eval(prev, child))
            setattr(module, k, nn.Identity())
        else:
            fold(child)
        name, prev = k, child
    return module


def partition(x, groups=512):
    # Binary median splits along two-means directions keep leaves balanced.
    n, d = x.shape
    extra = (-n) % groups
    ids = torch.arange(n + extra) % n
    ids = ids[None]
    while len(ids) < groups:
        block = x[ids]
        centers = block.mean(1, keepdim=True)
        axis = block[:, 0:1] - centers
        for _ in range(4):
            value = torch.bmm(block, axis.transpose(1, 2)).squeeze(2)
            order = value.argsort(1)
            if _ < 3:
                pos = order[:, : order.size(1) // 2]
                axis = (
                    block.gather(1, pos[:, :, None].expand(-1, -1, d)).mean(
                        1, keepdim=True
                    )
                    - centers
                )
        ids = ids.gather(1, order).reshape(2 * len(ids), -1)
    return ids


class Search:
    def __init__(self, bank, ids, probes=6):
        self.cells = bank.T.contiguous()[ids.long()]
        self.centers = F.normalize(self.cells.mean(1), dim=1).T.contiguous()
        self.cells = self.cells.transpose(1, 2).contiguous()
        self.probes = probes

    def __call__(self, q):
        f = q.reshape(-1, q.size(-1)).contiguous()
        matches = (
            (f @ self.centers).topk(self.probes, dim=1, sorted=False).indices.flatten()
        )
        counts = torch.bincount(matches, minlength=len(self.cells))
        ordered = matches.argsort() // self.probes
        offsets = counts.cumsum(0) - counts
        out = torch.full((len(f),), -torch.inf)
        high = int(counts.max())
        width = 16
        while width // 2 < high or width == 16:
            cells = torch.where(
                (counts <= width) & (counts > (0 if width == 16 else width // 2))
            )[0]
            if len(cells):
                col = torch.arange(width)[None]
                valid = col < counts[cells, None]
                indices = ordered[
                    (offsets[cells, None] + col).clamp_max(len(ordered) - 1)
                ]
                s = torch.bmm(f[indices], self.cells[cells]).amax(2)
                out.scatter_reduce_(0, indices[valid], s[valid], reduce="amax")
            width *= 2
        return out


class Cpu:
    def __init__(self, engine, ids=None, probes=6):
        self.net = fold(engine.model).to(memory_format=torch.channels_last)
        if ids is None:
            ids = partition(engine.detail.T.contiguous())
        self.search = Search(engine.detail, ids, probes)
        self.bank = engine.context
        self.full = engine.detail
        self.w = torch.from_numpy(engine.params[0])

    def run(self, x, y):
        maps = []
        for inp, detail in [(x, True), (y, False)]:
            f = feature(self.net, inp.to(memory_format=torch.channels_last))[0]
            z = self.search(f) if detail else (f @ self.bank).amax(1)
            if detail:
                # Exact rescore of all 3x3 neighborhoods of the eight most
                # suspicious positions. The spatial weights are fixed at fit.
                h, w = self.net.grid
                weighted = F.avg_pool2d((2 - z).view(1, h, w), 3, 1, 1)[0] * self.w
                peaks = weighted.flatten().topk(8).indices
                offsets = torch.tensor([-w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1])
                ids = (peaks[:, None] + offsets).flatten().clamp(0, h * w - 1).unique()
                z[ids] = (f[ids] @ self.full).amax(1)
            maps.append((2 - z).view(1, *self.net.grid).numpy())
        return maps
