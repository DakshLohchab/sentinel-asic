"""Valid convolutions are the last fully supported outputs of causal left padding."""

import torch
from torch import nn
from torch.nn import functional as F
from sentinel.p12.network import Front
from .core import TARGET


class Block(nn.Module):
    def __init__(self, a, b, d, s):
        super().__init__()
        self.stem = a == 1
        self.stride = s
        self.k = 4 if self.stem else 5
        self.span = (self.k - 1) * d
        w = 5 if self.stem else 3
        self.conv = nn.Conv2d(
            a,
            b if self.stem else a,
            (self.k, w),
            (1, s),
            (0, w // 2),
            (d, 1),
            a,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(self.conv.out_channels)
        self.mid = nn.Identity()
        if not self.stem:
            self.pw = nn.Conv2d(a, b, 1, bias=False)
            self.norm = nn.BatchNorm2d(b)
        self.out = nn.Identity()

    def forward(self, x):
        y = self.bn(self.conv(x))
        if not self.stem:
            skip = x[:, :, self.span :, :: self.stride]
            y = self.norm(self.pw(self.mid(F.relu(y))))
            y = y + F.pad(skip, (0, 0, 0, 0, 0, y.shape[1] - skip.shape[1]))
        return self.out(F.relu(y))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Identity()
        self.blocks = nn.ModuleList(
            Block(*args)
            for args in [
                (1, 8, 1, 2),
                (8, 20, 1, 2),
                (20, 40, 2, 2),
                (40, 64, 4, 2),
                (64, 96, 4, 1),
            ]
        )
        self.mix = nn.Sequential(
            nn.Linear(96, 96, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.Identity(),
            nn.Linear(96, 96, bias=False),
            nn.BatchNorm1d(96),
        )
        self.embedding = nn.Identity()
        self.pooled = nn.Identity()
        self.head = nn.Linear(96, 36)
        self.completion = None

    def mixer(self, x):
        h = x.mean(-1).transpose(1, 2)
        return self.embedding(F.relu(h + self.mix(h.reshape(-1, 96)).reshape_as(h)))

    def encode(self, x):
        x = self.input(x)
        for b in self.blocks:
            x = b(x)
        return self.mixer(x)

    def pair(self, x):
        h = self.encode(x)
        return self.pooled((h[:, 0::8][:, :-1] + h[:, 8::8]) * 0.5)

    def forward(self, x):
        return self.head(self.pair(x)[:, -1])


def word(z):
    z = z.float()
    return z[..., TARGET] - torch.logsumexp(
        torch.cat([z[..., :TARGET], z[..., TARGET + 1 :]], -1), -1
    )


def dependencies(net):
    graph = [{0, -8}]
    for b in reversed(net.blocks):
        d = b.conv.dilation[0]
        graph.insert(0, {i - k * d for i in graph[0] for k in range(b.k)})
    return graph


class Cache:
    """Absolute Mel index cache. Compute only missing temporal positions."""

    def __init__(self, net):
        assert not net.training
        self.net = net
        self.graph = dependencies(net)
        self.reset()

    def reset(self):
        self.last = None
        self.store = [{} for _ in self.graph]
        self.emb = {}

    @torch.no_grad()
    def step(self, mel, t):
        if self.last != t - 8:
            self.reset()
        cold = self.last is None
        expected = 56 if cold else 8
        assert mel.shape == (1, 1, expected, 32)
        self.last = t
        for j, row in enumerate(self.net.input(mel).split(1, 2)):
            self.store[0][t - expected + j + 1] = row
        self.count = []
        for i, b in enumerate(self.net.blocks, 1):
            src, dst = self.store[i - 1 : i + 1]
            need = sorted(t + k for k in self.graph[i] if t + k not in dst)
            self.count.append(len(need))
            # Only d-spaced inputs are read. Pack sparse windows as a batch.
            d = b.conv.dilation[0]
            blank = torch.zeros_like(next(iter(src.values())))
            batch = torch.cat(
                [
                    torch.cat(
                        [
                            src[j - k] if k % d == 0 else blank
                            for k in range(b.span, -1, -1)
                        ],
                        2,
                    )
                    for j in need
                ],
                0,
            )
            dst.update(zip(need, b(batch).split(1, 0), strict=True))
        for j in (t - 8, t):
            if j not in self.emb:
                self.emb[j] = self.net.mixer(self.store[-1][j])[:, 0]
        pair = self.net.pooled((self.emb[t - 8] + self.emb[t]) * 0.5)
        self.emb = {t: self.emb[t]}
        for i, keys in enumerate(self.graph):
            self.store[i] = {t + k: self.store[i][t + k] for k in keys}
        return self.net.head(pair), pair
