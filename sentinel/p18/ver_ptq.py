"""Hardware-exact BN-folded INT8/UINT8 PTQ & integer export for Phase 1.8 VerifV4/V7/V8.

Mirrors sentinel/p18/qat.py conventions:
- Per-channel symmetric INT8 weights ([-127, 127])
- Asymmetric UINT8 post-ReLU activations ([0, 255])
- Symmetric signed INT8 for pre-ReLU inputs (mel_tail, ordered_emb, aux_raw, scalars, dw outputs)
- Exact BatchNorm1d folding into pw1, pw2, pw3, emb_proj, aux_proj before quantization
- Exports compact .npz (int8 weights, int32 biases, Q31 dyadic requant M/shift) + .json manifest
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .qat import _dyadic_requant, _quantize_w_tensor, fake_quant_weight_per_ch
from .verifier_v4 import VerifV4, _aux_margin_max


def _fold_c1d_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv = gamma / torch.sqrt(var + bn.eps)
    w_f = w * inv.view(-1, 1, 1)
    b0 = conv.bias.detach().float() if conv.bias is not None else torch.zeros_like(mean)
    b_f = (b0 - mean) * inv + beta
    return w_f, b_f


def _fold_lin_bn(lin: nn.Linear, bn: nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    w = lin.weight.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv = gamma / torch.sqrt(var + bn.eps)
    w_f = w * inv.view(-1, 1)
    b0 = lin.bias.detach().float() if lin.bias is not None else torch.zeros_like(mean)
    b_f = (b0 - mean) * inv + beta
    return w_f, b_f


def _fq_act(x: torch.Tensor, cmax: float, *, unsigned: bool) -> torch.Tensor:
    qmax = 255.0 if unsigned else 127.0
    scale = max(float(cmax), 1e-6) / qmax
    xc = torch.clamp(x, 0.0, cmax) if unsigned else torch.clamp(x, -cmax, cmax)
    return torch.round(xc / scale) * scale


class FoldedVerifPTQ(nn.Module):
    """Exact BN-folded VerifV4 with configurable W8/A8 fake-quant and train-only calibration."""

    def __init__(self, src: VerifV4):
        super().__init__()
        self.mel_frames = src.mel_frames
        self.channels = src.channels
        self.bottleneck = src.bottleneck
        self.emb_proj_dim = src.emb_proj_dim
        self.aux_dim = src.aux_dim
        self.aux_proj_dim = src.aux_proj_dim
        self.hidden_dim = src.hidden_dim
        self.n_taps = src.n_taps

        self.dw1 = nn.Conv1d(32, 32, 3, stride=2, padding=0, groups=32, bias=False)
        self.dw1.weight.data.copy_(src.dw1.weight.detach().float())
        self.pw1 = nn.Conv1d(32, self.channels, 1, bias=True)
        w1, b1 = _fold_c1d_bn(src.pw1, src.bn1)
        self.pw1.weight.data.copy_(w1)
        self.pw1.bias.data.copy_(b1)

        self.dw2 = nn.Conv1d(self.channels, self.channels, 3, stride=1, padding=0, groups=self.channels, bias=False)
        self.dw2.weight.data.copy_(src.dw2.weight.detach().float())
        self.pw2 = nn.Conv1d(self.channels, self.channels, 1, bias=True)
        w2, b2 = _fold_c1d_bn(src.pw2, src.bn2)
        self.pw2.weight.data.copy_(w2)
        self.pw2.bias.data.copy_(b2)

        self.pw3 = nn.Conv1d(self.channels, self.bottleneck, 1, bias=True)
        w3, b3 = _fold_c1d_bn(src.pw3, src.bn3)
        self.pw3.weight.data.copy_(w3)
        self.pw3.bias.data.copy_(b3)

        self.emb_proj = nn.Linear(src.emb_proj.in_features, self.emb_proj_dim, bias=True)
        ew, eb = _fold_lin_bn(src.emb_proj, src.emb_bn)
        self.emb_proj.weight.data.copy_(ew)
        self.emb_proj.bias.data.copy_(eb)

        self.aux_proj = nn.Linear(self.aux_dim, self.aux_proj_dim, bias=True)
        aw, ab = _fold_lin_bn(src.aux_proj, src.aux_bn)
        self.aux_proj.weight.data.copy_(aw)
        self.aux_proj.bias.data.copy_(ab)

        self.fc1 = nn.Linear(src.fc1.in_features, self.hidden_dim, bias=True)
        self.fc1.weight.data.copy_(src.fc1.weight.detach().float())
        self.fc1.bias.data.copy_(src.fc1.bias.detach().float())

        self.fc2 = nn.Linear(self.hidden_dim, 4, bias=True)
        self.fc2.weight.data.copy_(src.fc2.weight.detach().float())
        self.fc2.bias.data.copy_(src.fc2.bias.detach().float())

        self.act_max: dict[str, float] = {}
        self.unsigned_map = {
            "mel_in": False,
            "dw1_out": False,
            "pw1_out": True,
            "dw2_out": False,
            "pw2_out": True,
            "pw3_out": True,
            "emb_in": True,
            "emb_out": True,
            "aux_in": False,
            "aux_out": True,
            "fc1_in": False,
            "fc1_out": True,
        }
        self.quant_w = False
        self.quant_a = False
        self._calib: dict[str, list[torch.Tensor]] | None = None

    def _qa(self, name: str, x: torch.Tensor) -> torch.Tensor:
        if self._calib is not None:
            v = x.detach().reshape(-1).float().cpu()
            self._calib.setdefault(name, []).append(v.clamp(min=0.0) if self.unsigned_map[name] else v.abs())
            return x
        if self.quant_a and name in self.act_max:
            return _fq_act(x, self.act_max[name], unsigned=self.unsigned_map[name])
        return x

    def _cw(self, w: torch.Tensor) -> torch.Tensor:
        return fake_quant_weight_per_ch(w) if self.quant_w else w

    def finish_calib(self, quantile: float = 0.9999, margin: float = 1.05):
        if not self._calib:
            return
        for k, parts in self._calib.items():
            v = torch.cat(parts).numpy()
            mx = float(np.max(v)) if quantile >= 1.0 else float(np.quantile(v, quantile))
            self.act_max[k] = max(mx * margin, 1e-3)
        self._calib = None

    def forward(
        self,
        mel_tail: torch.Tensor,
        ordered_emb: torch.Tensor,
        z_wake: torch.Tensor,
        aux_raw: torch.Tensor,
        margin_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mel_tail.ndim == 4:
            mel_tail = mel_tail.squeeze(1)
        x = self._qa("mel_in", mel_tail.transpose(1, 2))
        x = self._qa("dw1_out", F.conv1d(x, self._cw(self.dw1.weight), stride=2, groups=32))
        x = self._qa("pw1_out", F.relu(F.conv1d(x, self._cw(self.pw1.weight), self.pw1.bias)))
        x = self._qa("dw2_out", F.conv1d(x, self._cw(self.dw2.weight), stride=1, groups=self.channels))
        x = self._qa("pw2_out", F.relu(F.conv1d(x, self._cw(self.pw2.weight), self.pw2.bias)))
        x = self._qa("pw3_out", F.relu(F.conv1d(x, self._cw(self.pw3.weight), self.pw3.bias)))

        t_out = x.shape[-1]
        b0, b1, b2 = t_out // 4, t_out // 2, (3 * t_out) // 4
        m_feat = torch.cat(
            (
                x[..., :b0].mean(dim=-1),
                x[..., b0:b1].mean(dim=-1),
                x[..., b1:b2].mean(dim=-1),
                x[..., b2:].mean(dim=-1),
                x[..., -1],
            ),
            dim=-1,
        )
        b, nt, d = ordered_emb.shape
        eo = self._qa("emb_in", ordered_emb.reshape(b * nt, d))
        e = self._qa("emb_out", F.relu(F.linear(eo, self._cw(self.emb_proj.weight), self.emb_proj.bias)))
        e = e.view(b, nt * self.emb_proj_dim)
        ai = self._qa("aux_in", aux_raw)
        a = self._qa("aux_out", F.relu(F.linear(ai, self._cw(self.aux_proj.weight), self.aux_proj.bias)))
        if margin_max is None:
            margin_max = _aux_margin_max(aux_raw)
        scalars = torch.stack((z_wake.reshape(b), margin_max.reshape(b)), dim=-1)
        f1i = self._qa("fc1_in", torch.cat((m_feat, e, a, scalars), dim=-1))
        h = self._qa("fc1_out", F.relu(F.linear(f1i, self._cw(self.fc1.weight), self.fc1.bias)))
        return F.linear(h, self._cw(self.fc2.weight), self.fc2.bias)


def export_verif_int8(model: FoldedVerifPTQ, npz_path: Path, json_path: Path) -> dict:
    """Export BN-folded INT8 weights, INT32 biases, and Q31 dyadic multipliers for VerifV4/V7/V8."""
    arrays: dict[str, np.ndarray] = {}
    layers_meta: dict[str, dict] = {}

    def scale_of(act_name: str) -> float:
        qmax = 255.0 if model.unsigned_map[act_name] else 127.0
        return float(model.act_max[act_name]) / qmax

    def pack(name: str, w: torch.Tensor, b: torch.Tensor | None, in_name: str, out_name: str | None):
        wi, ws = _quantize_w_tensor(w)
        si = scale_of(in_name)
        so = None if out_name is None else scale_of(out_name)
        arrays[f"{name}.w_int8"] = wi
        arrays[f"{name}.w_scale"] = ws
        if b is not None:
            arrays[f"{name}.b_int32"] = np.round(b.detach().cpu().float().numpy() / (si * ws)).astype(np.int32)
        else:
            arrays[f"{name}.b_int32"] = np.zeros(wi.shape[0], dtype=np.int32)
        if so is not None:
            ms, sh = zip(*[_dyadic_requant(float(si * w_s / so)) for w_s in ws])
            arrays[f"{name}.req_m"] = np.array(ms, dtype=np.int32)
            arrays[f"{name}.req_shift"] = np.array(sh, dtype=np.int32)
        layers_meta[name] = {
            "shape": list(wi.shape),
            "s_in": si,
            "s_out": so,
            "in_unsigned": model.unsigned_map[in_name],
            "out_unsigned": None if out_name is None else model.unsigned_map[out_name],
        }

    pack("dw1", model.dw1.weight, None, "mel_in", "dw1_out")
    pack("pw1", model.pw1.weight, model.pw1.bias, "dw1_out", "pw1_out")
    pack("dw2", model.dw2.weight, None, "pw1_out", "dw2_out")
    pack("pw2", model.pw2.weight, model.pw2.bias, "dw2_out", "pw2_out")
    pack("pw3", model.pw3.weight, model.pw3.bias, "pw2_out", "pw3_out")
    pack("emb_proj", model.emb_proj.weight, model.emb_proj.bias, "emb_in", "emb_out")
    pack("aux_proj", model.aux_proj.weight, model.aux_proj.bias, "aux_in", "aux_out")
    pack("fc1", model.fc1.weight, model.fc1.bias, "fc1_in", "fc1_out")
    pack("fc2", model.fc2.weight, model.fc2.bias, "fc1_out", None)

    w_bytes = sum(int(arrays[k].size) for k in arrays if k.endswith(".w_int8"))
    meta_words = sum(
        int(arrays[k].size) for k in arrays if k.endswith((".b_int32", ".req_m", ".req_shift"))
    )
    manifest = {
        "mel_frames": model.mel_frames,
        "channels": model.channels,
        "bottleneck": model.bottleneck,
        "w_int8_bytes": w_bytes,
        "meta_words": meta_words,
        "meta_bytes": meta_words * 4,
        "act_max": {k: round(float(v), 6) for k, v in model.act_max.items()},
        "layers": layers_meta,
    }
    np.savez_compressed(npz_path, **arrays)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _ = math.isfinite(w_bytes)
    return manifest
