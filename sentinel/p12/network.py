"""Causal frequency-strided CNN and absolute-index execution schedules."""

from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F


def mel(n=512):
    edges = 700 * (
        torch.logspace(
            0, torch.log10(torch.tensor(1 + 8000 / 700)), 34, dtype=torch.float64
        )
        - 1
    )
    edges[-1] = 8000
    f = torch.fft.rfftfreq(n, 1 / 16000)[None]
    l, c, r = [edges[i : i + 32, None] for i in range(3)]
    w = torch.minimum((f - l) / (c - l), (r - f) / (r - c)).clamp_min(0)
    if (w.sum(1) == 0).any():
        raise ValueError("empty band")
    return (w / w.sum(1, keepdim=True)).float()


class Front(nn.Module):
    def __init__(self, n=512, hop=256):
        super().__init__()
        self.n, self.hop = n, hop
        self.register_buffer("hann", torch.hann_window(n, periodic=False))
        self.register_buffer("bank", mel(n))
        self.register_buffer("mean", torch.zeros(32))
        self.register_buffer("std", torch.ones(32))

    def forward(self, audio):
        windows = audio.unfold(-1, self.n, self.hop)
        power = torch.fft.rfft(windows * self.hann).abs().square()
        return ((power @ self.bank.T).clamp_min(1e-12).log2() - self.mean) / self.std

    def fit(self, train):
        x = self(train).reshape(-1, 32)
        self.std[:] = x.std(0).clamp_min(1e-4)
        self.mean[:] = x.mean(0)


class Stage(nn.Module):
    def __init__(self, a, b, k, d, s):
        super().__init__()
        width = 5 if a == 1 else 3
        self.conv = nn.Conv2d(
            a,
            b if a == 1 else a,
            (k, width),
            (1, s),
            (0, width // 2),
            (d, 1),
            a,
            bias=False,
        )
        self.act = nn.Sequential(nn.BatchNorm2d(self.conv.out_channels), nn.ReLU())
        self.project = (
            nn.Identity()
            if a == 1
            else nn.Sequential(
                nn.Conv2d(a, b, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()
            )
        )
        self.span = (k - 1) * d

    def forward(self, x, spacing=1, step=1):
        c = self.conv
        y = F.conv2d(
            x,
            c.weight,
            c.bias,
            (step, c.stride[1]),
            c.padding,
            (c.dilation[0] // spacing, 1),
            c.groups,
        )
        return self.project(self.act(y))


class CNN(nn.Module):
    def __init__(self, frames=63):
        super().__init__()
        channels = [1, 16, 24, 32, 48, 64, 96]
        dilation = [1, 1, 2, 4, 8, 16] if frames == 127 else [1, 1, 2, 4, 4, 4]
        self.blocks = nn.ModuleList(
            Stage(a, b, k, d, s)
            for a, b, k, d, s in zip(
                channels,
                channels[1:],
                [4 if frames == 64 else 3] + [5] * 5,
                dilation,
                [2, 2, 2, 2, 1, 1],
            )
        )
        self.head = nn.Linear(96, 3)
        self.frames = 1 + sum(b.span for b in self.blocks)
        assert self.frames == frames

    def sequence(self, x):
        layers = []
        for b in self.blocks:
            x = b(F.pad(x, (0, 0, b.span, 0)))
            layers.append(x)
        return layers

    def forward(self, x):
        return self.head(self.sequence(x)[-1][:, :, -1].mean(-1))

    def costs(self):
        width = 32
        result = []
        for b in self.blocks:
            width //= b.conv.stride[1]
            result.append(
                width
                * sum(m.weight.numel() for m in b.modules() if isinstance(m, nn.Conv2d))
            )
        return result

    def folded(self):
        result = deepcopy(self).eval()
        for b in result.blocks:
            b.conv = nn.utils.fuse_conv_bn_eval(b.conv, b.act[0])
            b.act[0] = nn.Identity()
            if isinstance(b.project, nn.Sequential):
                b.project[0] = nn.utils.fuse_conv_bn_eval(b.project[0], b.project[1])
                b.project[1] = nn.Identity()
        return result


def dependencies(model, tick):
    ids = [[tick]]
    for b in reversed(model.blocks):
        c = b.conv
        ids.insert(
            0,
            sorted(
                {j - i * c.dilation[0] for j in ids[0] for i in range(c.kernel_size[0])}
            ),
        )
    return ids


def oracle(model, x, tick):
    """Enumerate operands independently, one position per batch element."""
    ids = dependencies(model, tick)
    layers = []
    for i, b in enumerate(model.blocks):
        c = b.conv
        windows = torch.cat(
            [
                x[
                    :,
                    :,
                    [
                        ids[i].index(j - k * c.dilation[0])
                        for k in reversed(range(c.kernel_size[0]))
                    ],
                ]
                for j in ids[i + 1]
            ]
        )
        y = b(windows, c.dilation[0])
        x = torch.cat(y.chunk(len(ids[i + 1])), dim=2)
        layers.append(x)
    return layers


class Cache:
    """Six compact sliding rings. Each update copies the suffix to slot zero."""

    def __init__(self, model, kind="selective", period=8):
        if model.training:
            raise ValueError("requires frozen BN")
        self.model, self.kind, self.period = model, kind, period
        self.end = None
        self.rings = {}
        self.reads = self.writes = self.peak = 0
        self.mac = 0
        self.ids = []
        self.costs = model.costs()
        self.spaces = [1] * 7
        if kind == "selective":
            graph = dependencies(model, 0)
            self.spaces = [v[1] - v[0] if len(v) > 1 else period for v in graph]
            for v, s in zip(graph, self.spaces):
                if v != list(range(v[0], 1, s)) or period % s:
                    raise ValueError("irregular graph")

    def update(self, x, tick):
        cold = self.end is None
        if not cold and tick != self.end + self.period:
            raise ValueError("reset after gap")
        if x.size(2) != (self.model.frames if cold else self.period):
            raise ValueError("invalid frame count")
        layers = []
        self.ids = []
        for i, b in enumerate(self.model.blocks):
            spacing, step = self.spaces[i : i + 2]
            n = b.span // spacing
            if not cold:
                t, old = self.rings[i]
                if t != tick - self.period or old.size(2) != n:
                    raise ValueError("missing dependency")
                self.reads += old.numel()
                x = torch.cat([old, x], 2)
            elif self.kind == "padded":
                x = F.pad(x, (0, 0, b.span, 0))
            self.rings[i] = (tick, x[:, :, -n:].clone())
            self.writes += self.rings[i][1].numel()
            stride = step // spacing
            # Align the last output, not the first, to the global tick.
            offset = (x.size(2) - n - 1) % stride
            y = b(x[:, :, offset:], spacing, stride)
            self.peak = max(
                self.peak,
                x.numel() + y.numel() + sum(z.numel() for _, z in self.rings.values()),
            )
            self.mac += y.size(2) * self.costs[i]
            self.ids.append(list(range(tick - (y.size(2) - 1) * step, tick + 1, step)))
            layers.append(y)
            x = y
        self.end = tick
        self.mac += self.model.head.weight.numel()
        return self.model.head(x[:, :, -1].mean(-1)), layers


class Round(nn.Module):
    """Symmetric signed fake quantization at frozen activation boundaries."""

    def __init__(self):
        super().__init__()
        self.limit = 1e-9
        self.collect = True
        self.clipped = self.total = 0

    def forward(self, x):
        if self.collect:
            self.limit = max(self.limit, x.abs().max().item())
            return x
        scale = self.limit / 127
        self.clipped += int((x.abs() > self.limit).sum())
        self.total += x.numel()
        return (x / scale).round().clamp(-127, 127) * scale


def simulate(model, train_features):
    q = model.folded()
    scales = {}
    with torch.no_grad():
        for b in q.blocks:
            b.act.append(Round())
            if isinstance(b.project, nn.Sequential):
                b.project.append(Round())
        for name, m in q.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w = m.weight
                s = w.flatten(1).abs().amax(1).clamp_min(1e-9) / 127
                scales[name] = s.tolist()
                s = s.view(-1, *([1] * (w.ndim - 1)))
                w.copy_((w / s).round().clamp(-127, 127) * s)
        q(train_features)
        for m in q.modules():
            if isinstance(m, Round):
                m.collect = False
    return q, scales
