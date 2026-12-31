"""Causal BC-ResNet-inspired wake-word detector with SubSpectralNorm and sparse cache.

Key properties:
- Uses the full 16,384-sample ring (63 Mel frames @ 16 ms hop = 1,008 ms context)
  with zero extra PCM ring SRAM.
- Causal 2D frequency depthwise + SubSpectralNorm (SSN) preserves sub-band formant
  structure (/m/, /a:/, /v/, /n/); 1D temporal dilated depthwise + pointwise runs
  on frequency-averaged features (4x-8x cheaper than 2D pointwise), then broadcasts
  back to 2D residual (Kim et al., Interspeech 2021).
- Ordered multi-tap temporal readout (default offsets (24, 16, 8, 0) = 384 ms
  trajectory) into a compact binary wake head; clean 35-class auxiliary head ONLY
  (no CUT_CLASS pollution and no fake linearly-divided phoneme labels).
- Bit-accurate sparse absolute-frame cache (CacheP18) with verified dense parity.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.model import Row, activity

RING_FRAMES = 63  # (16384 - 512) // 256 + 1 = 63 Mel frames = 1,008 ms


class SubSpectralNorm(nn.Module):
    """Per-sub-band BatchNorm2d preserving frequency-dependent statistics."""

    def __init__(self, channels: int, sub_bands: int = 4, eps: float = 1e-5):
        super().__init__()
        self.sub_bands = int(sub_bands)
        self.bn = nn.BatchNorm2d(channels * self.sub_bands, eps=eps)

    def forward(self, x):
        # x: (B, C, T, F)
        b, c, t, f = x.shape
        if f % self.sub_bands != 0:
            raise ValueError(f"freq dim {f} not divisible by sub_bands {self.sub_bands}")
        sb = self.sub_bands
        # Split freq axis into sb sub-bands folded into channels for independent BN.
        y = x.view(b, c, t, sb, f // sb).permute(0, 1, 3, 2, 4).reshape(b, c * sb, t, f // sb)
        y = self.bn(y)
        return y.view(b, c, sb, t, f // sb).permute(0, 1, 3, 2, 4).reshape(b, c, t, f)


class CausalBCBlock(nn.Module):
    """Causal BC-ResNet block operating on (B, C, T, F).

    Valid temporal convolutions with dilation d and kernel k consume exactly
    span = (k - 1) * d past frames per output frame (zero future lookahead).
    """

    def __init__(
        self,
        c_in: int,
        c_out: int,
        *,
        k_time: int = 3,
        dilation: int = 1,
        f_stride: int = 1,
        sub_bands: int = 4,
        transition: bool = False,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.k_time = int(k_time)
        self.dilation = int(dilation)
        self.f_stride = int(f_stride)
        self.span = (self.k_time - 1) * self.dilation
        self.transition = bool(transition or c_in != c_out or f_stride != 1)
        self.dropout_p = float(dropout)

        if self.transition:
            self.trans_pool = (
                nn.AvgPool2d(kernel_size=(1, self.f_stride), stride=(1, self.f_stride))
                if self.f_stride > 1
                else nn.Identity()
            )
            self.trans_pw = nn.Conv2d(c_in, c_out, 1, bias=False)
            self.trans_bn = nn.BatchNorm2d(c_out)
        else:
            self.trans_pool = None
            self.trans_pw = None
            self.trans_bn = None

        # f2: frequency depthwise (1 x 3) at F_out + SSN (sub-band statistics preserved).
        self.f_dw = nn.Conv2d(
            c_out,
            c_out,
            kernel_size=(1, 3),
            stride=(1, 1),
            padding=(0, 1),
            groups=c_out,
            bias=False,
        )
        self.ssn = SubSpectralNorm(c_out, sub_bands=sub_bands)

        # f1: 1D causal temporal depthwise (k_time, 1) + BN + ReLU + PW(1x1) on freq-mean.
        self.t_dw = nn.Conv2d(
            c_out,
            c_out,
            kernel_size=(self.k_time, 1),
            dilation=(self.dilation, 1),
            padding=(0, 0),
            groups=c_out,
            bias=False,
        )
        self.t_bn = nn.BatchNorm2d(c_out)
        self.t_pw = nn.Conv2d(c_out, c_out, kernel_size=1, bias=False)
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        # x: (B, c_in, T_in, F_in) where T_in >= span + 1
        if self.transition:
            x = F.relu(self.trans_bn(self.trans_pw(self.trans_pool(x))))
        # Keep causal aligned tail for the 2D residual branch.
        f2 = self.ssn(self.f_dw(x))  # (B, c_out, T_in, F_out)
        f2_aligned = f2[:, :, self.span :, :]
        # Collapse freq AFTER f2 (preserves sub-band info inside f2 and residual).
        s = f2.mean(dim=-1, keepdim=True)  # (B, c_out, T_in, 1)
        f1 = self.t_pw(F.relu(self.t_bn(self.t_dw(s))))  # (B, c_out, T_out, 1)
        f1 = self.drop(f1)
        # Broadcast 1D temporal feature back onto 2D frequency map.
        if self.transition:
            return F.relu(f2_aligned + f1)
        return F.relu(x[:, :, self.span :, :] + f2_aligned + f1)


class BCWake(nn.Module):
    """Causal BC-ResNet wake-word model covering the full 1,008 ms PCM ring.

    Default C56_h24 topology uses stem stride (2, 2) (32 ms stem cadence, 4x finer
    than the 128 ms decision tick) so cold start stays inside the 128 ms deadline
    (122.2 ms @ 10 MHz serial 1 MAC/cyc) while preserving full 1,008 ms RF.
    """

    def __init__(
        self,
        stem_channels: int = 8,
        stem_t_stride: int = 2,
        stages=(
            # (c_out, k_time, dilation, f_stride, sub_bands)
            (16, 3, 1, 2, 4),   # F: 16 -> 8, span_s=2
            (24, 3, 2, 2, 4),   # F: 8 -> 4,  span_s=4
            (36, 3, 2, 1, 2),   # F: 4 -> 4,  span_s=4
            (56, 3, 4, 1, 2),   # F: 4 -> 4,  span_s=8
        ),
        taps=(12, 8, 4, 0),  # stem coords -> (384, 256, 128, 0) ms @ stem_t_stride=2
        head_hidden: int = 24,
        dropout: float = 0.05,
        n_classes: int = 35,
    ):
        super().__init__()
        if stem_t_stride not in (1, 2):
            raise ValueError("stem_t_stride must be 1 or 2")
        taps = tuple(sorted((int(t) for t in taps), reverse=True))
        if taps[-1] != 0 or len(taps) < 2:
            raise ValueError("taps must include 0 and at least two offsets")
        self.stem_channels = int(stem_channels)
        self.stem_t_stride = int(stem_t_stride)
        self.taps = taps
        self.n_taps = len(taps)
        self.head_hidden = int(head_hidden)
        self.n_classes = int(n_classes)
        self.step_s = 8 // self.stem_t_stride

        # Causal stem: (k_time=3, k_freq=5), stride=(stem_t_stride, 2), F: 32 -> 16
        self.stem_k_time = 3
        self.stem_span = 2
        self.stem_conv = nn.Conv2d(
            1,
            self.stem_channels,
            kernel_size=(self.stem_k_time, 5),
            stride=(self.stem_t_stride, 2),
            padding=(0, 2),
            bias=False,
        )
        self.stem_bn = nn.BatchNorm2d(self.stem_channels)

        blocks = []
        c_prev = self.stem_channels
        f_prev = 16
        for c_out, kt, dil, fs, sb in stages:
            blocks.append(
                CausalBCBlock(
                    c_prev,
                    c_out,
                    k_time=kt,
                    dilation=dil,
                    f_stride=fs,
                    sub_bands=sb,
                    transition=(c_prev != c_out or fs != 1),
                    dropout=dropout,
                )
            )
            c_prev = c_out
            f_prev //= fs
        self.blocks = nn.ModuleList(blocks)
        self.c_out = c_prev
        self.f_out = f_prev

        # Per-frame frequency collapse preserving sub-band identity.
        self.proj = nn.Linear(self.c_out * self.f_out, self.c_out, bias=False)
        self.proj_bn = nn.BatchNorm1d(self.c_out)

        # Training-only clean 35-class auxiliary classifier (0 deployed cost).
        self.head = nn.Linear(self.c_out, self.n_classes)

        # Deployed binary wake head over ordered taps [h(t-off_0), ..., h(t)].
        in_dim = self.c_out * self.n_taps
        if self.head_hidden > 0:
            self.wake = nn.Sequential(
                nn.Linear(in_dim, self.head_hidden),
                nn.ReLU(),
                nn.Linear(self.head_hidden, 1),
            )
        else:
            self.wake = nn.Linear(in_dim, 1)

        # Exact mathematical receptive field (in 16 ms Mel frames).
        self.block_span_s = sum(b.span for b in self.blocks)
        self.tap_span = self.taps[0]
        self.stem_frames_needed = self.block_span_s + 1 + self.tap_span
        self.rf_frames = self.stem_t_stride * (self.stem_frames_needed - 1) + self.stem_k_time
        self.block_span = self.stem_t_stride * self.block_span_s + (self.stem_k_time - 1)
        if self.rf_frames > RING_FRAMES:
            raise ValueError(
                f"RF ({self.rf_frames} frames) exceeds {RING_FRAMES}-frame PCM ring!"
            )
        # Left offset in Mel frames so dense ticks align identically to FIRST = 16,384 samples.
        rem_mel = RING_FRAMES - self.rf_frames
        if rem_mel % self.stem_t_stride != 0:
            raise ValueError(f"RING_FRAMES - rf_frames ({rem_mel}) must be divisible by stem_t_stride")
        self.extra_left = rem_mel // self.stem_t_stride

    def _stem(self, x):
        return F.relu(self.stem_bn(self.stem_conv(x)))

    def _embed_frame(self, feat_2d):
        # feat_2d: (B, C, T, F_out) -> (B, T, C)
        b, c, t, f = feat_2d.shape
        flat = feat_2d.permute(0, 2, 1, 3).reshape(b * t, c * f)
        y = F.relu(self.proj_bn(self.proj(flat)))
        return y.view(b, t, c)

    def encode(self, x):
        y = self._stem(x)
        for b in self.blocks:
            y = b(y)
        return self._embed_frame(y)

    def ticks_from_emb(self, h):
        # h: (B, T_out, C)
        base = self.extra_left + self.tap_span
        tick_ids = list(range(base, h.shape[1], self.step_s))
        parts = [h[:, [i - off for i in tick_ids]] for off in self.taps]
        return torch.cat(parts, dim=-1), tick_ids

    def forward(self, x, auxiliary=False):
        h = self.encode(x)
        ordered, _ = self.ticks_from_emb(h)
        z = self.wake(ordered).squeeze(-1)
        if auxiliary:
            c = self.c_out
            # Mean across ordered taps for training-only 35-class CE.
            emb = ordered.view(*ordered.shape[:-1], self.n_taps, c).mean(dim=-2)
            return z, self.head(emb)
        return z


def dependencies_p18(net: BCWake):
    """Exact backward relative frame indices required at every stage for tick t=0.

    Level 0 is in 16 ms Mel frame coords relative to the newest Mel frame t.
    Levels 1..len(blocks)+1 are in stem-strided coords relative to s = (t - 2) // stem_t_stride.
    """
    graph = [{-off for off in net.taps}]
    for b in reversed(net.blocks):
        d = b.dilation
        k = b.k_time
        graph.insert(0, {i - j * d for i in graph[0] for j in range(k)})
    ts = net.stem_t_stride
    mel_rel = {ts * s_rel - k for s_rel in graph[0] for k in range(net.stem_k_time)}
    graph.insert(0, mel_rel)
    return graph


class CacheP18:
    """Sparse absolute-frame cache for exact causal streaming parity."""

    def __init__(self, net: BCWake):
        if net.training:
            raise ValueError("freeze BN before caching")
        self.net = net
        self.graph = dependencies_p18(net)
        self.min_rel = min(self.graph[0])
        self.rf_frames = -self.min_rel + 1
        self.reset()

    def reset(self):
        self.last = None
        self.store = [{} for _ in self.graph]
        self.emb = {}

    def _run_block_sparse(self, block: CausalBCBlock, src: dict, need: list[int]):
        d = block.dilation
        blank = torch.zeros_like(next(iter(src.values())))
        windows = [
            torch.cat(
                [src[j - k] if k % d == 0 else blank for k in range(block.span, -1, -1)],
                dim=2,
            )
            for j in need
        ]
        return block(torch.cat(windows, dim=0)).split(1, dim=0)

    def _run_stem_sparse(self, src: dict, need_s: list[int], t_ref: int, s_ref: int):
        ts = self.net.stem_t_stride
        # Stem index s_abs corresponds to Mel end frame t_ref + ts * (s_abs - s_ref).
        windows = [
            torch.cat(
                [src[t_ref + ts * (j - s_ref) - k] for k in range(self.net.stem_k_time - 1, -1, -1)],
                dim=2,
            )
            for j in need_s
        ]
        return self.net._stem(torch.cat(windows, dim=0)).split(1, dim=0)

    @torch.inference_mode()
    def step(self, mel_in, t: int):
        if self.net.training or t < self.rf_frames - 1 or (self.last is not None and t <= self.last):
            raise ValueError("invalid frame or training mode")
        if self.last != t - 8:
            self.reset()
        frames = self.rf_frames if self.last is None else 8
        if mel_in.shape != (1, 1, frames, 32):
            raise ValueError(f"Expected {frames} frames, got {mel_in.shape}")
        self.store[0].update(enumerate(mel_in.split(1, dim=2), t + 1 - frames))
        ts = self.net.stem_t_stride
        s_ref = (t - (self.net.stem_k_time - 1)) // ts
        self.count = []
        # Stem (level 0 -> 1)
        need1 = sorted(s_ref + k for k in self.graph[1] if s_ref + k not in self.store[1])
        self.count.append(len(need1))
        if need1:
            self.store[1].update(
                zip(need1, self._run_stem_sparse(self.store[0], need1, t, s_ref), strict=True)
            )
        # BC blocks (level i -> i+1)
        for i, block in enumerate(self.net.blocks, start=2):
            src, dst = self.store[i - 1], self.store[i]
            want = sorted(s_ref + k for k in self.graph[i] if s_ref + k not in dst)
            self.count.append(len(want))
            if want:
                dst.update(zip(want, self._run_block_sparse(block, src, want), strict=True))
        self.store[0] = {t + k: self.store[0][t + k] for k in self.graph[0]}
        for i in range(1, len(self.graph)):
            self.store[i] = {s_ref + k: self.store[i][s_ref + k] for k in self.graph[i]}
        parts = []
        for off in self.net.taps:
            abs_idx = s_ref - off
            if abs_idx not in self.emb:
                self.emb[abs_idx] = self.net._embed_frame(self.store[-1][abs_idx])[:, 0]
            parts.append(self.emb[abs_idx])
        keep_min = s_ref + self.net.step_s - self.net.tap_span
        self.emb = {k: v for k, v in self.emb.items() if k >= keep_min}
        ordered = torch.cat(parts, dim=1)
        self.last = t
        return self.net.wake(ordered).squeeze(1), ordered


@torch.inference_mode()
def dense_p18(net: BCWake, front, chunks):
    if net.training:
        raise ValueError("evaluation only")
    carry = np.empty(0, "f")
    z = []
    # Full 16,384-sample ring yields 63 frames starting at offset 0.
    ring_offset = (RING_FRAMES - net.rf_frames) * 256
    for chunk in chunks:
        x = np.concatenate((carry, chunk))
        n = max(0, 1 + (len(x) - FIRST) // STEP)
        if n:
            pcm = torch.as_tensor(
                x[ring_offset : FIRST + (n - 1) * STEP],
                device=front.mean.device,
                dtype=torch.float32,
            )
            z.append(net(front(pcm)[None, None])[0].cpu().numpy())
        carry = x[n * STEP :].copy()
    return np.concatenate(z) if z else np.empty(0, "f")


@torch.inference_mode()
def stream_p18(net: BCWake, front, chunks, live=None):
    """Causal ring driver verifying G4b_fixed skips FFT/CNN during sleep."""
    if live is None:
        chunks = list(chunks)
        live = activity(chunks)
    ring = np.empty((64, 256), "f")
    rows = []
    cache = None
    rf = net.rf_frames
    for k, (hop, on) in enumerate(zip(chunks_to_hops(chunks), live, strict=True), 1):
        ring[(k - 1) % 64] = hop
        if not on:
            cache = None
        elif k >= 64 and k % 8 == 0:
            cold = cache is None
            if cold:
                cache = CacheP18(net)
            n_hops = (rf + 1) if cold else 9
            x = ring[np.arange(k - n_hops, k) % 64].reshape(-1)
            mel_in = front(torch.as_tensor(x, device=front.mean.device))[None, None]
            z, _ = cache.step(mel_in, k - 2)
            rows.append(Row((k - 64) // 8, cold, float(z.item())))
    return rows


def chunks_to_hops(chunks):
    from sentinel.p12.stream import blocks
    return blocks(chunks)


def parity_p18(net: BCWake, front, audio_1d):
    """Verify dense vs sparse CacheP18 parity (returns max_error, ticks, gated_ticks)."""
    live = activity([audio_1d])
    d = dense_p18(net, front, [audio_1d])
    rows = stream_p18(net, front, [audio_1d], live=live)
    err = max(abs(r.score - float(d[r.index])) for r in rows) if rows else 0.0
    return {"ticks": len(d), "gated_ticks": len(rows), "max_error": float(err)}
