"""Hardware-exact INT8/UINT8 Quantization-Aware Training (QAT) for Phase 1.8 BCWake.

Design:
- Folds every BatchNorm2d/BatchNorm1d and unrolls SubSpectralNorm (f_dw + SSN)
  into exact per-(channel, sub_band) Conv2d(1x3) + bias weights BEFORE QAT starts,
  eliminating BN drift between QAT training and deployed integer silicon.
- Uses hardware-authentic asymmetric UINT8 ([0, 255]) after every ReLU (doubling
  precision vs signed INT8 [-127, 127]) and symmetric per-channel INT8 ([-127, 127])
  for weights; symmetric signed INT8 for pre-ReLU/residual tensors (mel_in, f2, s, t_pw).
- Calibrates activation clipping ranges strictly on train-only DrawP18V2 batches
  (zero dev/cal/test leakage) and refines clip bounds with STE (LSQ-lite / PACT).
- Anchors QAT with frozen-FP32 positive-only wake KD + aux KD + hard recognition loss
  (zero cut, pair-ranking, or spike losses) so streaming recall stays intact.
- Exports compact integer weights (int8), biases (int32), and Q31 dyadic requant
  multipliers (M, shift) plus a golden true-integer CPU parity verifier for RTL.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sentinel.download import digest
from sentinel.p17b.train import freq_mask, update_ema

from .arch import RING_FRAMES, BCWake, CausalBCBlock
from .budget import estimate_p18
from .distill_v5 import distill_loss_terms
from .evaluate import review_p18
from .recog_max import DrawP18V2, labels_recog_max, load_frozen_front_v2, lr_at_v2
from .recog_v3 import (
    N_CLASSES_V3,
    NONWORD_CLASS,
    build_p18_v3_net,
    evaluate_aux_streaming_quick,
    objective_recog_v3,
)


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv = gamma / torch.sqrt(var + bn.eps)
    w_fold = w * inv.view(-1, 1, 1, 1)
    b_base = conv.bias.detach().float() if conv.bias is not None else torch.zeros_like(mean)
    b_fold = (b_base - mean) * inv + beta
    return w_fold, b_fold


def fold_linear_bn(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    w = lin.weight.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv = gamma / torch.sqrt(var + bn.eps)
    w_fold = w * inv.view(-1, 1)
    b_base = lin.bias.detach().float() if lin.bias is not None else torch.zeros_like(mean)
    b_fold = (b_base - mean) * inv + beta
    return w_fold, b_fold


def extract_ssn_affine(ssn) -> tuple[torch.Tensor, torch.Tensor]:
    bn = ssn.bn
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv = gamma / torch.sqrt(var + bn.eps)
    bias = beta - mean * inv
    c_out = gamma.numel() // ssn.sub_bands
    return inv.view(c_out, ssn.sub_bands), bias.view(c_out, ssn.sub_bands)


def fake_quant_weight_per_ch(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)  # 127 for INT8
    dims = tuple(range(1, w.ndim))
    max_abs = w.detach().abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
    scale = max_abs / qmax
    scaled = w / scale
    q = torch.clamp(scaled, -qmax, qmax)
    q_r = q + (q.round() - q).detach()
    return q_r * scale


class ActQuant(nn.Module):
    """Hardware-authentic INT8 (symmetric) or UINT8 (post-ReLU asymmetric) fake quantizer."""

    def __init__(self, init_max: float = 4.0, *, unsigned: bool = False, bits: int = 8, learnable: bool = True):
        super().__init__()
        self.unsigned = bool(unsigned)
        self.bits = int(bits)
        self.qmax = float((1 << bits) - 1 if self.unsigned else (1 << (bits - 1)) - 1)
        self.qmin = 0.0 if self.unsigned else -self.qmax
        self.learnable = bool(learnable)
        init_log = math.log(max(float(init_max), 1e-3))
        t = torch.tensor(init_log, dtype=torch.float32)
        if self.learnable:
            self.log_clip = nn.Parameter(t)
        else:
            self.register_buffer("log_clip", t)
        self.enabled = True
        self._calibrating = False
        self._samples: list[torch.Tensor] = []

    @property
    def clip_max(self) -> torch.Tensor:
        return torch.exp(self.log_clip.clamp(-6.0, 6.0))

    @property
    def scale(self) -> float:
        return float(self.clip_max.detach().item()) / self.qmax

    def start_calib(self):
        self._calibrating = True
        self._samples = []

    def finish_calib(self, quantile: float = 0.9999, margin: float = 1.0):
        self._calibrating = False
        if not self._samples:
            return
        all_v = torch.cat(self._samples)
        if all_v.numel() > 1_500_000:
            idx = torch.linspace(0, all_v.numel() - 1, 1_500_000, dtype=torch.long)
            arr = all_v[idx].numpy()
        else:
            arr = all_v.numpy()
        val = float(np.max(arr)) if quantile >= 1.0 else float(np.quantile(arr, quantile))
        val = max(val * margin, 1e-3)
        with torch.no_grad():
            self.log_clip.fill_(math.log(val))
        self._samples = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._calibrating:
            with torch.no_grad():
                vals = x.detach().reshape(-1).float().cpu()
                if self.unsigned:
                    vals = vals.clamp(min=0.0)
                else:
                    vals = vals.abs()
                self._samples.append(vals)
            return x
        if not self.enabled:
            return x
        cmax = self.clip_max
        scale = cmax / self.qmax
        if self.unsigned:
            xc = torch.minimum(torch.clamp(x, min=0.0), cmax)
        else:
            xc = torch.maximum(torch.minimum(x, cmax), -cmax)
        scaled = xc / scale
        q = scaled + (scaled.round() - scaled).detach()
        return q * scale


def q_conv2d(conv: nn.Conv2d, x: torch.Tensor, quant_w: bool) -> torch.Tensor:
    w = fake_quant_weight_per_ch(conv.weight) if quant_w else conv.weight
    return F.conv2d(x, w, conv.bias, stride=conv.stride, padding=conv.padding, dilation=conv.dilation, groups=conv.groups)


def q_linear(lin: nn.Linear, x: torch.Tensor, quant_w: bool) -> torch.Tensor:
    w = fake_quant_weight_per_ch(lin.weight) if quant_w else lin.weight
    return F.linear(x, w, lin.bias)


class FoldedQATBlock(nn.Module):
    """Exact BN/SSN-folded CausalBCBlock with per-channel W8 and UINT8/INT8 activations."""

    def __init__(self, blk: CausalBCBlock, *, learnable_act: bool = True, quant_w: bool = True):
        super().__init__()
        self.c_in = blk.c_in
        self.c_out = blk.c_out
        self.k_time = blk.k_time
        self.dilation = blk.dilation
        self.f_stride = blk.f_stride
        self.span = blk.span
        self.transition = blk.transition
        self.sub_bands = blk.ssn.sub_bands
        self.quant_w = bool(quant_w)

        if self.transition:
            self.trans_pool = (
                nn.AvgPool2d(kernel_size=(1, self.f_stride), stride=(1, self.f_stride))
                if self.f_stride > 1
                else nn.Identity()
            )
            self.trans_pw = nn.Conv2d(self.c_in, self.c_out, 1, bias=True)
            tw, tb = fold_conv_bn(blk.trans_pw, blk.trans_bn)
            with torch.no_grad():
                self.trans_pw.weight.copy_(tw)
                self.trans_pw.bias.copy_(tb)
            self.trans_q = ActQuant(unsigned=True, learnable=learnable_act)
        else:
            self.trans_pool = None
            self.trans_pw = None
            self.trans_q = None

        # Unrolled per-(c_out, sub_band) f_dw + SSN: exact mathematical fold!
        fdw_w = blk.f_dw.weight.detach().float()  # (C, 1, 1, 3)
        ssn_scale, ssn_bias = extract_ssn_affine(blk.ssn)  # (C, SB)
        w_unr = fdw_w.unsqueeze(1) * ssn_scale.view(self.c_out, self.sub_bands, 1, 1, 1)
        self.f_dw_w = nn.Parameter(w_unr.reshape(self.c_out * self.sub_bands, 1, 1, 3).contiguous())
        self.f_dw_b = nn.Parameter(ssn_bias.reshape(self.c_out * self.sub_bands).contiguous())
        self.f2_q = ActQuant(unsigned=False, learnable=learnable_act)
        self.s_q = ActQuant(unsigned=False, learnable=learnable_act)

        # t_dw + t_bn folded
        self.t_dw = nn.Conv2d(
            self.c_out,
            self.c_out,
            kernel_size=(self.k_time, 1),
            dilation=(self.dilation, 1),
            padding=(0, 0),
            groups=self.c_out,
            bias=True,
        )
        dw_w, dw_b = fold_conv_bn(blk.t_dw, blk.t_bn)
        with torch.no_grad():
            self.t_dw.weight.copy_(dw_w)
            self.t_dw.bias.copy_(dw_b)
        self.tdw_q = ActQuant(unsigned=True, learnable=learnable_act)

        # t_pw (linear 1x1, no bias, no ReLU)
        self.t_pw = nn.Conv2d(self.c_out, self.c_out, kernel_size=1, bias=False)
        with torch.no_grad():
            self.t_pw.weight.copy_(blk.t_pw.weight.detach().float())
        self.tpw_q = ActQuant(unsigned=False, learnable=learnable_act)
        self.out_q = ActQuant(unsigned=True, learnable=learnable_act)

    def _apply_fdw_unrolled(self, x: torch.Tensor) -> torch.Tensor:
        _b, c, _t, f = x.shape
        sb = self.sub_bands
        band_w = f // sb
        xp = F.pad(x, (1, 1, 0, 0))
        w_all = fake_quant_weight_per_ch(self.f_dw_w) if self.quant_w else self.f_dw_w
        w_view = w_all.view(c, sb, 1, 1, 3)
        b_view = self.f_dw_b.view(c, sb)
        ys = []
        for s in range(sb):
            xs = xp[:, :, :, s * band_w : (s + 1) * band_w + 2]
            ys.append(F.conv2d(xs, w_view[:, s], b_view[:, s], groups=c))
        return torch.cat(ys, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.transition:
            x = F.relu(q_conv2d(self.trans_pw, self.trans_pool(x), self.quant_w))
            x = self.trans_q(x)
        f2 = self.f2_q(self._apply_fdw_unrolled(x))
        f2_aligned = f2[:, :, self.span :, :]
        s = self.s_q(f2.mean(dim=-1, keepdim=True))
        tdw = self.tdw_q(F.relu(q_conv2d(self.t_dw, s, self.quant_w)))
        f1 = self.tpw_q(q_conv2d(self.t_pw, tdw, self.quant_w))
        if self.transition:
            return self.out_q(F.relu(f2_aligned + f1))
        return self.out_q(F.relu(x[:, :, self.span :, :] + f2_aligned + f1))


class FoldedQATBCWake(nn.Module):
    """Drop-in BN/SSN-folded QAT replacement for BCWake (compatible with CacheP18/review_p18)."""

    def __init__(self, src: BCWake, *, learnable_act: bool = True, quant_w: bool = True):
        super().__init__()
        self.stem_channels = src.stem_channels
        self.stem_t_stride = src.stem_t_stride
        self.stem_k_time = src.stem_k_time
        self.stem_span = src.stem_span
        self.taps = src.taps
        self.n_taps = src.n_taps
        self.head_hidden = src.head_hidden
        self.n_classes = src.n_classes
        self.step_s = src.step_s
        self.c_out = src.c_out
        self.f_out = src.f_out
        self.block_span_s = src.block_span_s
        self.tap_span = src.tap_span
        self.stem_frames_needed = src.stem_frames_needed
        self.rf_frames = src.rf_frames
        self.block_span = src.block_span
        self.extra_left = src.extra_left
        self.quant_w = bool(quant_w)

        self.mel_q = ActQuant(unsigned=False, learnable=learnable_act)
        self.stem_conv = nn.Conv2d(
            1, self.stem_channels, kernel_size=(self.stem_k_time, 5), stride=(self.stem_t_stride, 2), padding=(0, 2), bias=True
        )
        sw, sb = fold_conv_bn(src.stem_conv, src.stem_bn)
        with torch.no_grad():
            self.stem_conv.weight.copy_(sw)
            self.stem_conv.bias.copy_(sb)
        self.stem_q = ActQuant(unsigned=True, learnable=learnable_act)

        self.blocks = nn.ModuleList(
            [FoldedQATBlock(b, learnable_act=learnable_act, quant_w=quant_w) for b in src.blocks]
        )

        self.proj = nn.Linear(self.c_out * self.f_out, self.c_out, bias=True)
        pw, pb = fold_linear_bn(src.proj, src.proj_bn)
        with torch.no_grad():
            self.proj.weight.copy_(pw)
            self.proj.bias.copy_(pb)
        self.proj_q = ActQuant(unsigned=True, learnable=learnable_act)

        # Training-only aux head (kept FP32 during QAT; exported separately as W8 if paired with VerifV8).
        self.head = nn.Linear(self.c_out, self.n_classes, bias=True)
        with torch.no_grad():
            self.head.weight.copy_(src.head.weight.detach().float())
            self.head.bias.copy_(src.head.bias.detach().float())

        linears = [m for m in src.wake.modules() if isinstance(m, nn.Linear)]
        if len(linears) == 2:
            self.wake_lin0 = nn.Linear(linears[0].in_features, linears[0].out_features, bias=True)
            self.wake_lin1 = nn.Linear(linears[1].in_features, linears[1].out_features, bias=True)
            with torch.no_grad():
                self.wake_lin0.weight.copy_(linears[0].weight.detach().float())
                self.wake_lin0.bias.copy_(linears[0].bias.detach().float())
                self.wake_lin1.weight.copy_(linears[1].weight.detach().float())
                self.wake_lin1.bias.copy_(linears[1].bias.detach().float())
            self.wake0_q = ActQuant(unsigned=True, learnable=learnable_act)
        else:
            raise ValueError(f"Expected 2-layer wake MLP, got {len(linears)} linears")

    def set_quant(self, *, quant_w: bool, quant_a: bool):
        self.quant_w = bool(quant_w)
        for b in self.blocks:
            b.quant_w = bool(quant_w)
        for m in self.modules():
            if isinstance(m, ActQuant):
                m.enabled = bool(quant_a)

    def start_calib(self):
        for m in self.modules():
            if isinstance(m, ActQuant):
                m.start_calib()

    def finish_calib(self, quantile: float = 0.9999, margin: float = 1.0):
        for m in self.modules():
            if isinstance(m, ActQuant):
                m.finish_calib(quantile=quantile, margin=margin)

    def _stem(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem_q(F.relu(q_conv2d(self.stem_conv, self.mel_q(x), self.quant_w)))

    def _embed_frame(self, feat_2d: torch.Tensor) -> torch.Tensor:
        b, c, t, f = feat_2d.shape
        flat = feat_2d.permute(0, 2, 1, 3).reshape(b * t, c * f)
        y = self.proj_q(F.relu(q_linear(self.proj, flat, self.quant_w)))
        return y.view(b, t, c)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        y = self._stem(x)
        for b in self.blocks:
            y = b(y)
        return self._embed_frame(y)

    def ticks_from_emb(self, h: torch.Tensor):
        base = self.extra_left + self.tap_span
        tick_ids = list(range(base, h.shape[1], self.step_s))
        parts = [h[:, [i - off for i in tick_ids]] for off in self.taps]
        return torch.cat(parts, dim=-1), tick_ids

    def wake(self, ordered: torch.Tensor) -> torch.Tensor:
        h = self.wake0_q(F.relu(q_linear(self.wake_lin0, ordered, self.quant_w)))
        return q_linear(self.wake_lin1, h, self.quant_w)

    def forward(self, x: torch.Tensor, auxiliary: bool = False):
        h = self.encode(x)
        ordered, _ = self.ticks_from_emb(h)
        z = self.wake(ordered).squeeze(-1)
        if auxiliary:
            emb = ordered.view(*ordered.shape[:-1], self.n_taps, self.c_out).mean(dim=-2)
            return z, self.head(emb)
        return z


def _dyadic_requant(real_mult: float, max_shift: int = 31) -> tuple[int, int]:
    """Approximate real_mult > 0 as M * 2^(-shift) with 0 <= M < 2^31."""
    if real_mult <= 0.0:
        return 0, 0
    best_m, best_s = 0, 0
    for s in range(max_shift, -1, -1):
        m = round(real_mult * (1 << s))
        if 0 < m < (1 << 31):
            best_m, best_s = int(m), int(s)
            break
    return best_m, best_s


def _quantize_w_tensor(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return (w_int8, scales_fp32) per output channel (dim=0)."""
    wf = w.detach().cpu().float()
    dims = tuple(range(1, wf.ndim))
    max_abs = wf.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
    scales = (max_abs / 127.0).squeeze()
    if scales.ndim == 0:
        scales = scales.unsqueeze(0)
    q = torch.clamp(torch.round(wf / (max_abs / 127.0)), -127, 127).to(torch.int8)
    return q.numpy(), scales.numpy().astype(np.float32)


def export_integer_bundle(model: FoldedQATBCWake, npz_path: Path, json_path: Path) -> dict:
    """Export int8 weights, int32 biases, Q31 dyadic requant multipliers, and scales."""
    model.eval()
    arrays: dict[str, np.ndarray] = {}
    manifest: dict = {"arch": {"c_out": model.c_out, "f_out": model.f_out, "taps": list(model.taps), "stem_t_stride": model.stem_t_stride, "rf_frames": model.rf_frames}, "layers": {}}

    def pack_conv_or_lin(name: str, w: torch.Tensor, b: torch.Tensor | None, s_in: float, s_out: float | None):
        wi, ws = _quantize_w_tensor(w)
        arrays[f"{name}.w_int8"] = wi
        arrays[f"{name}.w_scale"] = ws
        if b is not None:
            bf = b.detach().cpu().float().numpy()
            bi = np.round(bf / (s_in * ws)).astype(np.int32)
        else:
            bi = np.zeros(wi.shape[0], dtype=np.int32)
        arrays[f"{name}.b_int32"] = bi
        entry = {"s_in": float(s_in), "s_out": None if s_out is None else float(s_out), "shape": list(wi.shape)}
        if s_out is not None:
            ms, sh = zip(*[_dyadic_requant(float(s_in * w_s / s_out)) for w_s in ws])
            arrays[f"{name}.req_m"] = np.array(ms, dtype=np.int32)
            arrays[f"{name}.req_shift"] = np.array(sh, dtype=np.int32)
        manifest["layers"][name] = entry

    s_mel = model.mel_q.scale
    s_stem = model.stem_q.scale
    pack_conv_or_lin("stem", model.stem_conv.weight, model.stem_conv.bias, s_mel, s_stem)

    s_cur = s_stem
    for i, b in enumerate(model.blocks):
        p = f"b{i}"
        bm_fs = int(b.f_stride) if b.transition else 1
        if b.transition:
            s_tr = b.trans_q.scale
            # Fold AvgPool2d(1, f_stride) divisor into s_in so integer hardware sums without truncating!
            pack_conv_or_lin(f"{p}.trans_pw", b.trans_pw.weight, b.trans_pw.bias, s_cur / bm_fs, s_tr)
            s_x = s_tr
        else:
            s_x = s_cur
        s_f2 = b.f2_q.scale
        pack_conv_or_lin(f"{p}.f_dw_unrolled", b.f_dw_w, b.f_dw_b, s_x, s_f2)
        s_s = b.s_q.scale
        s_tdw = b.tdw_q.scale
        pack_conv_or_lin(f"{p}.t_dw", b.t_dw.weight, b.t_dw.bias, s_s, s_tdw)
        s_tpw = b.tpw_q.scale
        pack_conv_or_lin(f"{p}.t_pw", b.t_pw.weight, None, s_tdw, s_tpw)
        s_out = b.out_q.scale
        # Determine exact F_out for this block to fold 1/F_out directly into m_f2_to_s!
        f_blk = model.f_out
        for later in model.blocks[i + 1 :]:
            f_blk *= int(later.f_stride)
        manifest["layers"][p] = {
            "transition": bool(b.transition),
            "sub_bands": int(b.sub_bands),
            "f_stride": int(b.f_stride),
            "f_out_blk": int(f_blk),
            "k_time": int(b.k_time),
            "dilation": int(b.dilation),
            "s_x": float(s_x),
            "s_f2": float(s_f2),
            "s_s": float(s_s),
            "s_tpw": float(s_tpw),
            "s_out": float(s_out),
            "m_x_to_out": list(_dyadic_requant(s_x / s_out)),
            "m_f2_to_out": list(_dyadic_requant(s_f2 / s_out)),
            "m_f1_to_out": list(_dyadic_requant(s_tpw / s_out)),
            "m_f2sum_to_s": list(_dyadic_requant(s_f2 / (f_blk * s_s))),
        }
        s_cur = s_out

    s_proj = model.proj_q.scale
    pack_conv_or_lin("proj", model.proj.weight, model.proj.bias, s_cur, s_proj)
    s_w0 = model.wake0_q.scale
    pack_conv_or_lin("wake_lin0", model.wake_lin0.weight, model.wake_lin0.bias, s_proj, s_w0)
    # Final wake logit keeps exact int32 accumulator scale (s_w0 * w_scale).
    pack_conv_or_lin("wake_lin1", model.wake_lin1.weight, model.wake_lin1.bias, s_w0, None)
    # Training-only aux head exported as optional INT8 weights (used when paired with VerifV8).
    pack_conv_or_lin("aux_head", model.head.weight, model.head.bias, s_proj, None)

    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _req_i32(acc: np.ndarray, m: np.ndarray, shift: np.ndarray, qmin: int, qmax: int) -> np.ndarray:
    """Apply per-channel Q31 dyadic multiplier (acc * M + 2^(sh-1)) >> sh in int64 -> clamped int32."""
    m64 = m.astype(np.int64)
    sh64 = shift.astype(np.int64)
    if acc.ndim == 4:
        m64 = m64.reshape(1, -1, 1, 1)
        sh64 = sh64.reshape(1, -1, 1, 1)
    elif acc.ndim == 2:
        m64 = m64.reshape(1, -1)
        sh64 = sh64.reshape(1, -1)
    elif acc.ndim == 3:
        m64 = m64.reshape(1, 1, -1)
        sh64 = sh64.reshape(1, 1, -1)
    rnd = np.where(sh64 > 0, np.int64(1) << np.maximum(sh64 - 1, 0), np.int64(0))
    prod = acc.astype(np.int64) * m64 + rnd
    out = np.right_shift(prod, sh64)
    return np.clip(out, qmin, qmax).astype(np.int32)


def _req_scalar(acc: np.ndarray, ms: list[int], qmin: int, qmax: int) -> np.ndarray:
    m64, sh64 = np.int64(ms[0]), np.int64(ms[1])
    rnd = (np.int64(1) << (sh64 - 1)) if sh64 > 0 else np.int64(0)
    out = np.right_shift(acc.astype(np.int64) * m64 + rnd, sh64)
    return np.clip(out, qmin, qmax).astype(np.int32)


def integer_forward_verify(npz_path: Path, json_path: Path, model: FoldedQATBCWake, mel_x: torch.Tensor) -> dict:
    """True integer (INT32 MAC + dyadic Q31 requant) reference check vs FoldedQATBCWake."""
    arrays = np.load(npz_path)
    man = json.loads(Path(json_path).read_text(encoding="utf-8"))
    model.eval()
    with torch.inference_mode():
        z_fq = model(mel_x).cpu().numpy()

    def conv_i32(xi: np.ndarray, name: str, stride=(1, 1), pad=(0, 0), dilation=(1, 1), groups=1) -> np.ndarray:
        w = arrays[f"{name}.w_int8"].astype(np.float64)
        b = arrays[f"{name}.b_int32"].astype(np.float64)
        y = F.conv2d(
            torch.from_numpy(xi.astype(np.float64)),
            torch.from_numpy(w),
            torch.from_numpy(b),
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
        )
        return y.numpy().astype(np.int64)

    def lin_i32(xi: np.ndarray, name: str) -> np.ndarray:
        w = arrays[f"{name}.w_int8"].astype(np.float64)
        b = arrays[f"{name}.b_int32"].astype(np.float64)
        y = F.linear(torch.from_numpy(xi.astype(np.float64)), torch.from_numpy(w), torch.from_numpy(b))
        return y.numpy().astype(np.int64)

    s_mel = man["layers"]["stem"]["s_in"]
    x = np.clip(np.round(mel_x.cpu().numpy() / s_mel), -127, 127).astype(np.int32)
    x = _req_i32(conv_i32(x, "stem", stride=(model.stem_t_stride, 2), pad=(0, 2)), arrays["stem.req_m"], arrays["stem.req_shift"], 0, 255)

    for i, b in enumerate(model.blocks):
        p = f"b{i}"
        bm = man["layers"][p]
        if bm["transition"]:
            if bm["f_stride"] > 1:
                fs = bm["f_stride"]
                bb, cc, tt, ff = x.shape
                # Exact integer sum (divisor folded into trans_pw s_in / req_m — zero truncation!).
                x = x.reshape(bb, cc, tt, ff // fs, fs).sum(axis=-1).astype(np.int32)
            x = _req_i32(conv_i32(x, f"{p}.trans_pw"), arrays[f"{p}.trans_pw.req_m"], arrays[f"{p}.trans_pw.req_shift"], 0, 255)
        sb = bm["sub_bands"]
        bb, cc, tt, ff = x.shape
        bw = ff // sb
        xp = np.pad(x, ((0, 0), (0, 0), (0, 0), (1, 1)))
        w_all = arrays[f"{p}.f_dw_unrolled.w_int8"].reshape(cc, sb, 1, 1, 3).astype(np.float64)
        b_all = arrays[f"{p}.f_dw_unrolled.b_int32"].reshape(cc, sb).astype(np.float64)
        m_all = arrays[f"{p}.f_dw_unrolled.req_m"].reshape(cc, sb)
        sh_all = arrays[f"{p}.f_dw_unrolled.req_shift"].reshape(cc, sb)
        f2_parts = []
        for s in range(sb):
            xs = xp[:, :, :, s * bw : (s + 1) * bw + 2].astype(np.float64)
            acc = F.conv2d(torch.from_numpy(xs), torch.from_numpy(w_all[:, s]), torch.from_numpy(b_all[:, s]), groups=cc).numpy().astype(np.int64)
            f2_parts.append(_req_i32(acc, m_all[:, s], sh_all[:, s], -127, 127))
        f2 = np.concatenate(f2_parts, axis=-1)
        f2_al = f2[:, :, b.span :, :]
        # Exact integer sum (divisor 1/F_out folded into m_f2sum_to_s — zero truncation!).
        s_sum = f2.sum(axis=-1, keepdims=True)
        s_q = _req_scalar(s_sum, bm["m_f2sum_to_s"], -127, 127)
        tdw = _req_i32(
            conv_i32(s_q, f"{p}.t_dw", dilation=(bm["dilation"], 1), groups=cc),
            arrays[f"{p}.t_dw.req_m"],
            arrays[f"{p}.t_dw.req_shift"],
            0,
            255,
        )
        f1 = _req_i32(conv_i32(tdw, f"{p}.t_pw"), arrays[f"{p}.t_pw.req_m"], arrays[f"{p}.t_pw.req_shift"], -127, 127)
        # Keep INT16 headroom before residual summation (prevents premature saturation).
        f2_r = _req_scalar(f2_al, bm["m_f2_to_out"], -32768, 32767)
        f1_r = _req_scalar(f1, bm["m_f1_to_out"], -32768, 32767)
        if bm["transition"]:
            x = np.clip(f2_r + f1_r, 0, 255).astype(np.int32)
        else:
            xr = _req_scalar(x[:, :, b.span :, :], bm["m_x_to_out"], -32768, 32767)
            x = np.clip(xr + f2_r + f1_r, 0, 255).astype(np.int32)

    bb, cc, tt, ff = x.shape
    flat = x.transpose(0, 2, 1, 3).reshape(bb * tt, cc * ff)
    h = _req_i32(lin_i32(flat, "proj"), arrays["proj.req_m"], arrays["proj.req_shift"], 0, 255).reshape(bb, tt, cc)
    base = model.extra_left + model.tap_span
    tick_ids = list(range(base, h.shape[1], model.step_s))
    ordered = np.concatenate([h[:, [idx - off for idx in tick_ids]] for off in model.taps], axis=-1)
    w0 = _req_i32(lin_i32(ordered, "wake_lin0"), arrays["wake_lin0.req_m"], arrays["wake_lin0.req_shift"], 0, 255)
    z_acc = lin_i32(w0, "wake_lin1").squeeze(-1)
    z_scale = float(man["layers"]["wake_lin1"]["s_in"]) * float(arrays["wake_lin1.w_scale"][0])
    z_int = z_acc.astype(np.float64) * z_scale
    diff = z_int - z_fq
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_err = float(np.max(np.abs(diff)))
    r = float(np.corrcoef(z_fq.ravel(), z_int.ravel())[0, 1]) if z_fq.size > 1 and np.std(z_fq) > 0 else 1.0
    return {"pearson_r": r, "rmse": rmse, "max_abs_err": max_err, "n_ticks": int(z_fq.size)}


def signature_qat(cfg: dict, src_sha: str, front_sha: str) -> str:
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    for s in (src_sha, front_sha, json.dumps(cfg, sort_keys=True)):
        h.update(s.encode("utf-8"))
    return h.hexdigest()


class TrainerP18QAT:
    def __init__(self, train_split, cfg: dict, front_source: Path, src_ckpt: Path, device: str, *, wav_cache=None):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
        self.qcfg = cfg.get("qat", {})
        for k in ("cut_weight", "pair_rank_weight", "spike_weight"):
            if float(self.lcfg.get(k, 0.0)) != 0.0:
                raise ValueError(f"Stage 1 QAT forbids non-zero {k}")
        self.device = device
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.front, self.front_payload = load_frozen_front_v2(front_source, cfg, device)
        self.front_ref = {k: v.detach().cpu().clone() for k, v in self.front.state_dict().items()}

        src_ckpt = Path(src_ckpt)
        state = torch.load(src_ckpt, map_location="cpu", weights_only=False)
        if "source_ckpt_sha256" in state:
            self.src_sha = str(state["source_ckpt_sha256"])
        else:
            self.src_sha = digest(src_ckpt)
        exp_sha = cfg.get("source_checkpoint_sha256", "")
        if exp_sha and self.src_sha != exp_sha:
            raise ValueError(f"Source checkpoint SHA-256 mismatch: {self.src_sha} != {exp_sha}")

        teacher = build_p18_v3_net(cfg).to(device)
        teacher.load_state_dict(state["ema_net"], strict=True)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        self.teacher = teacher

        # Build folded QAT student directly from frozen FP32 teacher.
        learnable_act = bool(self.qcfg.get("learnable_act", True))
        self.net = FoldedQATBCWake(teacher.cpu(), learnable_act=learnable_act, quant_w=True).to(device)
        self.teacher.to(device)
        self.verify_fold_equivalence()

        self.sig = signature_qat(cfg, self.src_sha, self.front_payload["stats_sha256"])
        self.draw = DrawP18V2(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.neg_rng = np.random.default_rng(seed + 999)

        # Calibrate activation ranges strictly on train-only DrawP18V2 batches.
        self.calibrate_train_only(
            n_batches=int(self.qcfg.get("calib_batches", 8)),
            quantile=float(self.qcfg.get("calib_quantile", 0.9999)),
            margin=float(self.qcfg.get("calib_margin", 1.0)),
        )

        self.ema_decay = float(self.tcfg.get("ema_decay", 0.99))
        self.ema_net = copy.deepcopy(self.net).to(device)
        self.ema_net.load_state_dict(self.net.state_dict(), strict=True)
        # Slightly smaller LR for learnable log_clip bounds avoids oscillation.
        w_params = [p for n, p in self.net.named_parameters() if not n.endswith("log_clip")]
        a_params = [p for n, p in self.net.named_parameters() if n.endswith("log_clip")]
        pgs = [{"params": w_params, "weight_decay": float(cfg["weight_decay"]), "lr": lr_at_v2(1, cfg)}]
        if a_params:
            pgs.append({"params": a_params, "weight_decay": 0.0, "lr": lr_at_v2(1, cfg) * float(self.qcfg.get("act_lr_mult", 0.5))})
        self.opt = torch.optim.AdamW(pgs)
        self.updates = 0
        self.history = []
        self.reviews = []

    @torch.inference_mode()
    def verify_fold_equivalence(self):
        self.teacher.eval()
        self.net.eval()
        self.net.set_quant(quant_w=False, quant_a=False)
        x = torch.randn(2, 1, RING_FRAMES, 32, device=self.device)
        zt, at = self.teacher(x, auxiliary=True)
        zq, aq = self.net(x, auxiliary=True)
        dw = float((zt - zq).abs().max().item())
        da = float((at - aq).abs().max().item())
        self.net.set_quant(quant_w=True, quant_a=True)
        if dw > 1e-4 or da > 1e-4:
            raise RuntimeError(f"BN/SSN fold mismatch! wake_diff={dw}, aux_diff={da}")
        print(f"BN/SSN exact fold verified: wake_diff={dw:.2e}, aux_diff={da:.2e}", flush=True)

    @torch.inference_mode()
    def calibrate_train_only(self, n_batches: int, quantile: float, margin: float):
        self.net.eval()
        self.net.start_calib()
        for _ in range(n_batches):
            batch = self.draw.batch()
            pcm = torch.from_numpy(np.stack([s.pcm for s in batch])).to(self.device)
            mel = self.front(pcm)[:, None]
            self.net(mel)
        self.net.finish_calib(quantile=quantile, margin=margin)
        self.net.set_quant(quant_w=True, quant_a=True)
        scales = {n: round(m.scale, 6) for n, m in self.net.named_modules() if isinstance(m, ActQuant)}
        print(f"Train-only ActQuant calibration ({n_batches} batches, q={quantile}): {json.dumps(scales)}", flush=True)

    def assert_front_frozen(self):
        for k, v in self.front.state_dict().items():
            if not torch.equal(v.detach().cpu(), self.front_ref[k]):
                raise RuntimeError(f"Frozen FrontV2 mutated: {k}")

    def step(self, *, update: bool = True):
        self.net.train()
        self.front.eval()
        self.teacher.eval()
        epoch = 1 + self.updates // int(self.cfg["steps"])
        lr = lr_at_v2(epoch, self.cfg)
        act_mult = float(self.qcfg.get("act_lr_mult", 0.5))
        for i, g in enumerate(self.opt.param_groups):
            g["lr"] = lr if i == 0 else lr * act_mult
        batch = self.draw.batch()
        with torch.no_grad():
            x_clean = self.front(torch.from_numpy(np.stack([s.pcm for s in batch])).to(self.device))[:, None]
            x = freq_mask(
                x_clean.clone(),
                int(self.tcfg.get("freq_mask_max_width", 0)),
                float(self.tcfg.get("freq_mask_prob", 0.0)),
                self.aug_rng,
            )
            z_t, aux_t = self.teacher(x_clean, auxiliary=True)

        self.opt.zero_grad(set_to_none=True)
        z_s, aux_s = self.net(x, auxiliary=True)
        y = labels_recog_max(batch)
        hard_loss, stats = objective_recog_v3(z_s, aux_s, y, self.lcfg, rng=self.neg_rng)
        wake_mask = None
        if bool(self.lcfg.get("kd_wake_pos_only", True)):
            wake_mask = torch.zeros_like(z_s, dtype=torch.bool)
            if y.rows:
                rows_t = torch.as_tensor(y.rows, device=z_s.device)
                ev_t = torch.as_tensor(y.events, device=z_s.device, dtype=torch.bool)
                wake_mask[rows_t] = ev_t
        wake_kd, aux_kd = distill_loss_terms(z_s, aux_s, z_t, aux_t, self.lcfg, wake_mask=wake_mask)
        kw = float(self.lcfg.get("kd_wake_weight", 0.50))
        ka = float(self.lcfg.get("kd_aux_weight", 0.25))
        total = hard_loss + kw * wake_kd + ka * aux_kd
        if not torch.isfinite(total):
            raise ValueError("nonfinite QAT loss")
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), float(self.cfg["clip"]), error_if_nonfinite=True)
        stats["loss"] = float(total.detach().item())
        stats["hard_loss"] = float(hard_loss.detach().item())
        stats["wake_kd"] = float(wake_kd.detach().item())
        stats["aux_kd"] = float(aux_kd.detach().item())
        stats["grad_norm"] = float(gnorm.detach().item())
        if update:
            self.opt.step()
            self.updates += 1
            eff_decay = min(self.ema_decay, (1.0 + self.updates) / (10.0 + self.updates))
            update_ema(self.ema_net, self.net, eff_decay)
        return stats

    def save(self, path: Path):
        state = {
            "net": self.net.state_dict(),
            "ema_net": self.ema_net.state_dict(),
            "front": self.front.state_dict(),
            "front_stats": self.front_payload.get("front_stats", {}),
            "front_source_ckpt_sha256": self.front_payload["source_ckpt_sha256"],
            "front_stats_sha256": self.front_payload["stats_sha256"],
            "source_ckpt_sha256": self.src_sha,
            "updates": self.updates,
            "history": self.history,
            "reviews": self.reviews,
            "signature": self.sig,
            "config": self.cfg,
            "n_classes": N_CLASSES_V3,
            "nonword_class": NONWORD_CLASS,
            "qat_format": "folded_w8ch_a8u_relu_a8s_signed",
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))


def fit_p18_qat(
    train_split,
    dev_split,
    cfg: dict,
    front_source: Path,
    src_ckpt: Path,
    out_dir,
    *,
    authorized: bool = False,
    device: str = "cuda",
    wav_cache=None,
    deadline_monotonic: float | None = None,
):
    if not authorized:
        raise PermissionError("GPU training requires explicit authorization.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 1 QAT must run on CUDA GPU only.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18QAT(train_split, cfg, front_source, src_ckpt, device, wav_cache=wav_cache)
    cost = estimate_p18(trainer.teacher)
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_payload, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [0, 4, 8, 12, 16]))
    ckpt_every = int(cfg.get("checkpoint_every", 4))
    stage1_target = int(cfg.get("stage1_milestone_target", 95))

    def _run_review(ep_idx: int):
        ev_net = copy.deepcopy(trainer.ema_net).eval()
        ev_net.set_quant(quant_w=True, quant_a=True)
        pick, rep = review_p18(ev_net, trainer.front, dev_split, out, ep_idx, cost, stage1_target=stage1_target)
        dev_dir = out / f"dev_{ep_idx}"
        dev_dir.mkdir(parents=True, exist_ok=True)
        aux_sum = evaluate_aux_streaming_quick(ev_net, trainer.front, dev_split, device)
        (dev_dir / "aux_summary.json").write_text(json.dumps(aux_sum, indent=2))
        npz_p = out / f"int8_export_ep{ep_idx:02d}.npz"
        json_p = out / f"int8_manifest_ep{ep_idx:02d}.json"
        export_integer_bundle(ev_net, npz_p, json_p)
        # Integer-faithful check on 2 train-only batches
        mel_chk = trainer.front(torch.from_numpy(np.stack([s.pcm for s in trainer.draw.batch()[:8]])).to(device))[:, None]
        int_chk = integer_forward_verify(npz_p, json_p, ev_net.cpu(), mel_chk.cpu())
        (dev_dir / "integer_verify.json").write_text(json.dumps(int_chk, indent=2))
        print(f"QAT INT CHECK ep={ep_idx:02d}: {json.dumps(int_chk)}", flush=True)
        trainer.reviews.append({
            "epoch": ep_idx,
            "frozen_pass": pick["pass"],
            "best_fa_le_1": rep["best_fa_le_1"],
            "best_fa_eq_0": rep["best_fa_eq_0"],
            "integer_verify": int_chk,
            "aux_streaming": aux_sum,
        })

    if 0 in review_eps:
        trainer.save(out / "epoch_00.pt")
        _run_review(0)

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}", flush=True)
            trainer.save(out / f"budget_stop_ep{ep - 1:02d}.pt")
            break
        trainer.draw.begin_epoch()
        t0 = time.monotonic()
        acc = defaultdict(list)
        for _ in range(steps):
            st = trainer.step(update=True)
            for k, v in st.items():
                acc[k].append(v)
        trainer.assert_front_frozen()
        rec = {
            "epoch": ep,
            "updates": trainer.updates,
            "seconds": round(time.monotonic() - t0, 2),
            "lr": lr_at_v2(ep, cfg),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        trainer.history.append(rec)
        (out / "history.json").write_text(json.dumps(trainer.history, indent=2))
        m = rec["metrics"]
        print(
            f"QAT EP {ep:02d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.6f} "
            f"loss={m['loss']:.3f} hard={m['hard_loss']:.3f} wKD={m['wake_kd']:.3f} aKD={m['aux_kd']:.3f} "
            f"pkF={m.get('peak_full_mean', 0):.2f} mxCmp={m.get('max_comp_global', 0):.2f}",
            flush=True,
        )
        if ep % ckpt_every == 0 or ep in review_eps or ep == epochs:
            trainer.save(out / f"epoch_{ep:02d}.pt")
        if ep in review_eps:
            _run_review(ep)
    return trainer.reviews
