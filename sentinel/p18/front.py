"""Phase 1.8 log2-Mel frontend with fixed dynamic-range floor and active-speech norm.

Root cause RC-1: sentinel.p12.network.Front clamps power to 1e-12 (-39.86 bits),
inflating std to ~15.4 bits when digital-zero silence is present in fit batches.
FrontV2 keeps the exact 512/256/32 Hann-Mel bank while fixing the floor (default
1e-6, -19.93 bits / -60 dBFS) and fitting mean/std on active speech + ambient
frames exclusively from the training partition (never dev/cal/test).
"""

import numpy as np
import torch
from torch import nn

from sentinel.p12.network import mel


class FrontV2(nn.Module):
    def __init__(self, n=512, hop=256, n_mels=32, power_floor=1e-6):
        super().__init__()
        if n_mels != 32:
            raise ValueError("Phase 1.8 primary uses the 32-band Mel bank")
        self.n = int(n)
        self.hop = int(hop)
        self.n_mels = int(n_mels)
        self.power_floor = float(power_floor)
        self.register_buffer("hann", torch.hann_window(self.n, periodic=False))
        self.register_buffer("bank", mel(self.n))
        self.register_buffer("mean", torch.zeros(self.n_mels))
        self.register_buffer("std", torch.ones(self.n_mels))
        self.register_buffer("floor_t", torch.tensor(self.power_floor, dtype=torch.float32))

    def raw_log2(self, audio):
        windows = audio.unfold(-1, self.n, self.hop)
        power = torch.fft.rfft(windows * self.hann).abs().square()
        return (power @ self.bank.T).clamp_min(self.power_floor).log2()

    def forward(self, audio):
        return (self.raw_log2(audio) - self.mean) / self.std

    @torch.no_grad()
    def fit_active(self, audio, *, active_margin_bits=1.0, min_active_frac=0.05):
        """Fit per-band mean/std on train-only non-digital-zero frames.

        Excludes exact floor-clamped frames (digital-zero padding) so silent
        streams do not inflate std and compress speech formants into <1 sigma.
        """
        logm = self.raw_log2(audio)  # (B, T, F)
        floor_bits = float(np.log2(self.power_floor))
        # A frame is kept if its mean band energy exceeds floor + margin bits.
        active = logm.mean(dim=-1) > (floor_bits + active_margin_bits)
        kept = logm[active] if active.float().mean().item() >= min_active_frac else logm.reshape(-1, self.n_mels)
        self.mean[:] = kept.mean(0)
        self.std[:] = kept.std(0).clamp_min(0.5)
        return {
            "total_frames": int(active.numel()),
            "active_frames": int(active.sum().item()),
            "active_frac": float(active.float().mean().item()),
            "floor_bits": floor_bits,
            "mean_min": float(self.mean.min().item()),
            "mean_med": float(self.mean.median().item()),
            "mean_max": float(self.mean.max().item()),
            "std_min": float(self.std.min().item()),
            "std_med": float(self.std.median().item()),
            "std_max": float(self.std.max().item()),
        }
