"""FP32 training graph and sparse absolute-frame inference."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from sentinel.p12.stream import blocks
from sentinel.p13.gate import arm, features
from sentinel.p14.model import Residual, dependencies

from .decode import FIRST, STEP


class Wake(Residual):
    def __init__(self):
        super().__init__()
        self.wake = nn.Linear(192, 1)

    def pair(self, x):
        h = self.encode(x)[:, ::8]
        return torch.cat((h[:, :-1], h[:, 1:]), dim=-1)

    def forward(self, x, auxiliary=False):
        pair = self.pair(x)
        z = self.wake(pair).squeeze(-1)
        if auxiliary:
            return z, self.head((pair[..., :96] + pair[..., 96:]) * 0.5)
        return z


class Cache:
    """Same dependency graph as p14. Keep both ordered embeddings at readout."""

    def __init__(self, net):
        if net.training:
            raise ValueError("freeze BN before caching")
        self.net = net
        self.graph = dependencies(net)
        self.reset()

    def reset(self):
        self.last = None
        self.store = [{} for _ in self.graph]
        self.previous = None

    @torch.inference_mode()
    def step(self, mel, t):
        if self.net.training or t < 55 or (self.last is not None and t <= self.last):
            raise ValueError("invalid frame or training mode")
        if self.last != t - 8:
            self.reset()
        frames = 56 if self.last is None else 8
        if mel.shape != (1, 1, frames, 32):
            raise ValueError("supply real history on restart")
        self.store[0].update(enumerate(self.net.input(mel).split(1, 2), t + 1 - frames))
        self.count = []
        for i, block in enumerate(self.net.blocks, 1):
            src, dst = self.store[i - 1 : i + 1]
            want = sorted(t + k for k in self.graph[i] if t + k not in dst)
            self.count.append(len(want))
            d = block.conv.dilation[0]
            blank = torch.zeros_like(next(iter(src.values())))
            # Only d-spaced taps are used, including the current residual.
            windows = [
                torch.cat(
                    [
                        src[j - k] if k % d == 0 else blank
                        for k in range(block.span, -1, -1)
                    ],
                    2,
                )
                for j in want
            ]
            dst.update(zip(want, block(torch.cat(windows)).split(1), strict=True))
        for i, indices in enumerate(self.graph):
            self.store[i] = {t + k: self.store[i][t + k] for k in indices}
        if self.previous is None:
            self.previous = self.net.mixer(self.store[-1][t - 8])[:, 0]
        current = self.net.mixer(self.store[-1][t])[:, 0]
        ordered = torch.cat((self.previous, current), 1)
        self.previous, self.last = current, t
        return self.net.wake(ordered).squeeze(1), ordered


@torch.inference_mode()
def dense(net, front, chunks):
    if net.training:
        raise ValueError("evaluation only")
    carry = np.empty(0, "f")
    z = []
    for chunk in chunks:
        x = np.concatenate((carry, chunk))
        n = max(0, 1 + (len(x) - FIRST) // STEP)
        if n:
            pcm = torch.as_tensor(
                x[1792 : FIRST + (n - 1) * STEP],
                device=front.mean.device,
                dtype=torch.float32,
            )
            z.append(net(front(pcm)[None, None])[0].cpu().numpy())
        carry = x[n * STEP :].copy()
    return np.concatenate(z) if z else np.empty(0, "f")


def activity(chunks):
    return arm(features(chunks), "G4b_fixed")[0]


@dataclass(frozen=True)
class Row:
    index: int
    cold: bool
    score: float


@torch.inference_mode()
def stream(net, front, chunks, live=None):
    """Offline driver of the causal ring. Optional precomputed hop mask for tests."""
    if live is None:
        chunks = list(chunks)
        live = activity(chunks)
    ring = np.empty((64, 256), "f")
    rows = []
    cache = None
    for k, (hop, on) in enumerate(zip(blocks(chunks), live, strict=True), 1):
        ring[(k - 1) % 64] = hop
        if not on:
            cache = None
        elif k >= 64 and k % 8 == 0:
            cold = cache is None
            if cold:
                cache = Cache(net)
            n = 57 if cold else 9
            x = ring[np.arange(k - n, k) % 64].reshape(-1)
            mel = front(torch.as_tensor(x, device=front.mean.device))[None, None]
            z, _ = cache.step(mel, k - 2)
            rows.append(Row((k - 64) // 8, cold, float(z.item())))
    return rows
