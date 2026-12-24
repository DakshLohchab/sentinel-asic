"""Budget-compliant WakeV2 architectures with exact sparse absolute-frame CacheV2 parity.

CAND-F default: learned 1x2 frequency-band weighting (preserving low/high tilt for /n/ vs vowel),
bottleneck mixer (mix_h=64), and nonlinear [h_prev, h_curr, h_curr - h_prev] -> MLP(16) wake head.
29,965 deployed params, 13 SRAM banks, RF=912 ms, cold slack +36,875 cycles at 10 MHz.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sentinel.p12.stream import blocks
from sentinel.p14.model import Block
from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.model import Row, activity


class WakeV2(nn.Module):
    def __init__(
        self,
        channels=(8, 20, 40, 64, 96),
        dilations=(1, 1, 2, 4, 4),
        *,
        freq_mode="weight",
        mix_h=64,
        head_mode="mlp_diff",
        head_hidden=16,
        taps=(8, 0),
        aux_all_taps=False,
    ):
        super().__init__()
        c = list(channels)
        d = list(dilations)
        if len(c) != 5 or len(d) != 5:
            raise ValueError("Expected 5 channels and 5 dilations")
        taps = tuple(sorted((int(t) for t in taps), reverse=True))
        if taps[-1] != 0 or taps[0] != 8 or len(taps) < 2:
            raise ValueError("taps must start at 8 and end at 0, e.g. (8, 4, 2, 0)")
        self.channels = tuple(c)
        self.dilations = tuple(d)
        self.freq_mode = freq_mode
        self.mix_h = int(mix_h)
        self.head_mode = head_mode
        self.head_hidden = int(head_hidden)
        self.c_out = c[-1]
        self.taps = taps  # backward offsets from current frame t (e.g. (8, 4, 2, 0))
        self.n_taps = len(taps)
        self.aux_all_taps = bool(aux_all_taps)

        self.input = nn.Identity()
        strides = (2, 2, 2, 2, 1)
        pairs = [(1, c[0], d[0], strides[0])] + [
            (c[i - 1], c[i], d[i], strides[i]) for i in range(1, 5)
        ]
        self.blocks = nn.ModuleList(Block(*args) for args in pairs)

        if freq_mode == "mean":
            self.freq_wt = None
        elif freq_mode == "weight":
            self.freq_wt = nn.Parameter(torch.full((1, self.c_out, 1, 2), 0.5))
        elif freq_mode == "concat":
            self.freq_proj = nn.Linear(self.c_out * 2, self.c_out, bias=False)
            self.freq_wt = None
        else:
            raise ValueError(f"Unknown freq_mode: {freq_mode}")

        if self.mix_h > 0:
            self.mix = nn.Sequential(
                nn.Linear(self.c_out, self.mix_h, bias=False),
                nn.BatchNorm1d(self.mix_h),
                nn.ReLU(),
                nn.Identity(),
                nn.Linear(self.mix_h, self.c_out, bias=False),
                nn.BatchNorm1d(self.c_out),
            )
        else:
            self.mix = None

        self.embedding = nn.Identity()
        self.head = nn.Linear(self.c_out, 36)  # Training-only auxiliary head.

        # For mlp_diff: concat all n_taps embeddings + consecutive diffs (n_taps - 1).
        if head_mode == "linear":
            self.wake = nn.Linear(self.c_out * self.n_taps, 1)
        elif head_mode == "mlp_diff":
            in_dim = self.c_out * (2 * self.n_taps - 1)
            self.wake = nn.Sequential(
                nn.Linear(in_dim, self.head_hidden),
                nn.ReLU(),
                nn.Linear(self.head_hidden, 1),
            )
        elif head_mode == "mlp":
            self.wake = nn.Sequential(
                nn.Linear(self.c_out * self.n_taps, self.head_hidden),
                nn.ReLU(),
                nn.Linear(self.head_hidden, 1),
            )
        else:
            raise ValueError(f"Unknown head_mode: {head_mode}")

        self.span_frames = sum(b.span for b in self.blocks)  # 47 for d=(1,1,2,4,4)
        self.rf_frames = self.span_frames + 1 + 8            # 56 for d=(1,1,2,4,4)
        self.extra_left = 47 - self.span_frames              # align dense ticks to FIRST=16384

    def _pool_freq(self, x):
        if self.freq_mode == "mean":
            return x.mean(-1).transpose(1, 2)
        if self.freq_mode == "weight":
            return (x * self.freq_wt).sum(-1).transpose(1, 2)
        b, c, t, f = x.shape
        return self.freq_proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))

    def mixer(self, x):
        h = self._pool_freq(x)
        if self.mix is None:
            return self.embedding(h)
        return self.embedding(F.relu(h + self.mix(h.reshape(-1, self.c_out)).reshape_as(h)))

    def encode(self, x):
        x = self.input(x)
        for b in self.blocks:
            x = b(x)
        return self.mixer(x)

    def pair(self, x):
        h = self.encode(x)
        end_idx = h.shape[1]
        base = self.extra_left + 8
        ticks = list(range(base, end_idx, 8))
        # Stack ordered taps [h(t-8), ..., h(t)] per tick.
        parts = [h[:, [i - off for i in ticks]] for off in self.taps]
        return torch.cat(parts, dim=-1)

    def wake_from_pair(self, p_cat):
        if self.head_mode == "mlp_diff":
            c = self.c_out
            chunks = [p_cat[..., k * c : (k + 1) * c] for k in range(self.n_taps)]
            diffs = [chunks[k + 1] - chunks[k] for k in range(self.n_taps - 1)]
            return self.wake(torch.cat(chunks + diffs, dim=-1)).squeeze(-1)
        return self.wake(p_cat).squeeze(-1)

    def forward(self, x, auxiliary=False):
        pair = self.pair(x)
        z = self.wake_from_pair(pair)
        if auxiliary:
            c = self.c_out
            if self.aux_all_taps:
                emb = pair.view(*pair.shape[:-1], self.n_taps, c).mean(dim=-2)
            else:
                emb = (pair[..., :c] + pair[..., -c:]) * 0.5
            return z, self.head(emb)
        return z


def dependencies_v2(net):
    graph = [{-off for off in net.taps}]
    for b in reversed(net.blocks):
        d = b.conv.dilation[0]
        graph.insert(0, {i - k * d for i in graph[0] for k in range(b.k)})
    return graph


class CacheV2:
    """Sparse absolute-frame cache supporting arbitrary multi-tap WakeV2."""

    def __init__(self, net):
        if net.training:
            raise ValueError("freeze BN before caching")
        self.net = net
        self.graph = dependencies_v2(net)
        self.min_rel = min(self.graph[0])
        self.rf_frames = -self.min_rel + 1
        self.reset()

    def reset(self):
        self.last = None
        self.store = [{} for _ in self.graph]
        self.emb = {}

    @torch.inference_mode()
    def step(self, mel, t):
        if self.net.training or t < self.rf_frames - 1 or (self.last is not None and t <= self.last):
            raise ValueError("invalid frame or training mode")
        if self.last != t - 8:
            self.reset()
        frames = self.rf_frames if self.last is None else 8
        if mel.shape != (1, 1, frames, 32):
            raise ValueError(f"Expected {frames} frames, got {mel.shape}")
        self.store[0].update(enumerate(self.net.input(mel).split(1, 2), t + 1 - frames))
        self.count = []
        for i, block in enumerate(self.net.blocks, 1):
            src, dst = self.store[i - 1 : i + 1]
            want = sorted(t + k for k in self.graph[i] if t + k not in dst)
            self.count.append(len(want))
            d = block.conv.dilation[0]
            blank = torch.zeros_like(next(iter(src.values())))
            windows = [
                torch.cat(
                    [src[j - k] if k % d == 0 else blank for k in range(block.span, -1, -1)],
                    2,
                )
                for j in want
            ]
            dst.update(zip(want, block(torch.cat(windows)).split(1), strict=True))
        for i, indices in enumerate(self.graph):
            self.store[i] = {t + k: self.store[i][t + k] for k in indices}
        parts = []
        for off in self.net.taps:
            abs_idx = t - off
            if abs_idx not in self.emb:
                self.emb[abs_idx] = self.net.mixer(self.store[-1][abs_idx])[:, 0]
            parts.append(self.emb[abs_idx])
        # Keep only embeddings needed by future t+8 step (t matches future t-8).
        self.emb = {k: v for k, v in self.emb.items() if k >= t}
        ordered = torch.cat(parts, 1)
        self.last = t
        return self.net.wake_from_pair(ordered), ordered


def estimate_v2(net, clock=10_000_000, cycle_budget=1_280_000):
    """Exact planning estimate for WakeV2 matching sentinel/p17/budget.py to the cycle & byte."""
    from sentinel.p14.model import Front

    front = Front()
    graph = dependencies_v2(net)
    training = sum(p.numel() for p in net.parameters())
    deployed = training - sum(p.numel() for p in net.head.parameters())
    dim = net.c_out
    mix = (
        sum(m.weight.numel() for m in net.mix if isinstance(m, nn.Linear))
        if net.mix is not None
        else 0
    )
    freq_ops = 0
    if net.freq_mode == "weight":
        freq_ops = net.c_out * 2
    elif net.freq_mode == "concat":
        freq_ops = net.freq_proj.weight.numel()
    bins = front.bank.shape[1]
    nz = int(front.bank.count_nonzero())
    width = front.bank.shape[0]
    rows = [width]
    coeff = []
    skip = []
    result = []
    dense = 0
    frames = 184
    for b in net.blocks:
        width //= b.stride
        frames -= b.span
        row = width * (b.conv.out_channels if b.stem else b.pw.out_channels)
        rows.append(row)
        coeff.append(
            width * (b.conv.weight.numel() + (0 if b.stem else b.pw.weight.numel()))
        )
        skip.append(0 if b.stem else width * b.conv.in_channels)
        result.append(row + skip[-1])
        dense += frames * coeff[-1]
    ticks = (frames - 1) // 8
    aux = ticks * net.head.weight.numel()
    wake = sum(m.weight.numel() for m in net.wake.modules() if isinstance(m, nn.Linear))
    dense += frames * (mix + freq_ops) + ticks * wake + aux
    bn = sum(
        m.num_features
        for m in net.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    )
    warm = [len(s - {j - 8 for j in s}) for s in graph]
    cold = list(map(len, graph))
    slots = [(a + b) * r for a, b, r in zip(cold, warm, rows, strict=True)]
    storage = {
        "pcm": FIRST * 2,
        "parameters": 4 * deployed,
        "bn_statistics": 8 * bn,
        "sparse_cache": 4 * sum(slots),
        "embeddings": 8 * dim,
        "intermediate": 4 * (max(skip) + 2 * dim + max(rows)),
        "fft_complex": 8 * front.n,
        "power_mel": 4 * (bins + 32),
        "tables": 4 * (front.n + front.n + 2 * nz + 64),
        "gate_and_control": 2048,
    }
    banks = {
        "pcm": storage["pcm"],
        "weights": storage["parameters"] + storage["bn_statistics"],
        "activities": storage["sparse_cache"] + storage["embeddings"] + storage["intermediate"],
        "fft": storage["fft_complex"],
        "power": storage["power_mel"],
        "tables": storage["tables"],
        "gate": storage["gate_and_control"],
    }
    padded = {k: 32768 * math.ceil(v / 32768) for k, v in banks.items()}
    padded["fft"] = 2 * 32768
    data = {
        "deployed": deployed,
        "training": training,
        "dense_train_macs": dense,
        "dense_aux_macs": aux,
        "storage": storage,
        "bytes_total": sum(storage.values()),
        "bank_bytes": padded,
        "padded_bytes": sum(padded.values()),
        "banks_32k": sum(v // 32768 for v in padded.values()),
        "slots": slots,
        "bn_channels": bn,
        "rf_frames": net.rf_frames,
    }
    for name, counts in (("cold", cold), ("warm", warm)):
        n = counts[0]
        layers = [c * v for c, v in zip(counts[1:], coeff, strict=True)]
        mac = sum(layers) + counts[-1] * (mix + freq_ops) + wake
        outputs = (
            sum(c * v for c, v in zip(counts[1:], result, strict=True))
            + 2 * dim * counts[-1]
        )
        residuals = (
            sum(c * v for c, v in zip(counts[1:], skip, strict=True)) + dim * counts[-1]
        )
        spectral = n * (512 + 9 * (256 * 4 + 16) + 3 * bins + 2 * nz + 32 * 12 + 64)
        neural = mac + 4 * outputs + 2 * residuals + counts[-1] * dim * (width + 1) + 256
        pcm_gate = STEP * 8 + 8 * (3 * 63 + 4 * 48 + 64)
        transfer = 2 * n * 32 + sum(
            c * r for c, r in zip(counts[1:], rows[1:], strict=True)
        )
        startup = 20000 if name == "cold" else 512
        stalls = math.ceil(0.08 * (spectral + neural + transfer))
        cycles = spectral + neural + pcm_gate + transfer + startup + stalls
        data[name] = {
            "counts": counts,
            "layer_macs": layers,
            "mac": mac,
            "spectral": spectral,
            "neural": neural,
            "pcm_gate": pcm_gate,
            "transfer": transfer,
            "startup": startup,
            "stalls": stalls,
            "cycles": cycles,
            "ms": cycles * 1000 / clock,
            "slack": cycle_budget - cycles,
        }
    return data


@torch.inference_mode()
def parity_v2(net, front, pcm):
    """Verify dense vs sparse CacheV2 parity on arbitrary WakeV2."""
    if net.training:
        raise ValueError("eval mode required")
    # Dense path expects offset 1792 (56-frame RF). Pad or slice if net.rf_frames differs.
    from sentinel.p17.model import dense

    ref = dense(net, front, [pcm])
    rf = net.rf_frames
    n_hops_cold = rf + 1
    ring = np.empty((64, 256), "f")
    cache = None
    got = []
    live = activity([pcm])
    for k, (hop, on) in enumerate(zip(blocks([pcm]), live, strict=True), 1):
        ring[(k - 1) % 64] = hop
        if not on:
            cache = None
        elif k >= 64 and k % 8 == 0:
            cold = cache is None
            if cold:
                cache = CacheV2(net)
            n = n_hops_cold if cold else 9
            x = ring[np.arange(k - n, k) % 64].reshape(-1)
            mel = front(torch.as_tensor(x, device=front.mean.device))[None, None]
            z, _ = cache.step(mel, k - 2)
            got.append(Row((k - 64) // 8, cold, float(z.item())))
    # Compare dense vs continuous cached (all active)
    ring = np.empty((64, 256), "f")
    cache = CacheV2(net)
    cont = []
    for k, hop in enumerate(blocks([pcm]), 1):
        ring[(k - 1) % 64] = hop
        if k >= 64 and k % 8 == 0:
            cold = cache.last is None
            n = n_hops_cold if cold else 9
            x = ring[np.arange(k - n, k) % 64].reshape(-1)
            mel = front(torch.as_tensor(x, device=front.mean.device))[None, None]
            z, _ = cache.step(mel, k - 2)
            cont.append(float(z.item()))
    err = float(np.max(np.abs(ref - np.asarray(cont, "f")))) if len(ref) else 0.0
    if err > 1e-4:
        raise ValueError(f"CacheV2 parity error {err}")
    return {"ticks": len(ref), "gated_ticks": len(got), "max_error": err}
