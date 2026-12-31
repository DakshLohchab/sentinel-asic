"""CPU unit tests for Phase 1.8 INT8/UINT8 QAT module."""

from pathlib import Path

import numpy as np
import torch
import yaml

from sentinel.p18.arch import RING_FRAMES, parity_p18
from sentinel.p18.front import FrontV2
from sentinel.p18.qat import (
    ActQuant,
    FoldedQATBCWake,
    export_integer_bundle,
    integer_forward_verify,
)
from sentinel.p18.recog_v3 import build_p18_v3_net


def test_fold_equivalence_and_cache_parity():
    cfg = yaml.safe_load(Path("configs/p18_qat_v8_c64.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(0)
    src = build_p18_v3_net(cfg).eval()
    # Perturb BN stats to test non-trivial folding and SSN unrolling.
    for m in src.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.running_mean.normal_(0, 0.3)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.6, 1.4)
            m.bias.data.normal_(0, 0.2)

    qnet = FoldedQATBCWake(src, learnable_act=True, quant_w=False).eval()
    qnet.set_quant(quant_w=False, quant_a=False)
    x = torch.randn(2, 1, RING_FRAMES + 16, 32)
    with torch.inference_mode():
        zs, as_ = src(x, auxiliary=True)
        zq, aq = qnet(x, auxiliary=True)
    assert float((zs - zq).abs().max()) < 1e-4
    assert float((as_ - aq).abs().max()) < 1e-4

    # Check CacheP18 streaming parity on folded quantized net.
    qnet.start_calib()
    qnet(x)
    qnet.finish_calib(quantile=1.0, margin=1.05)
    qnet.set_quant(quant_w=True, quant_a=True)
    front = FrontV2(power_floor=1e-6).eval()
    rng = np.random.default_rng(1)
    audio = (rng.standard_normal(16000 * 3) * 0.08).astype(np.float32)
    p = parity_p18(qnet, front, audio)
    assert p["max_error"] < 1e-4, p


def test_ste_grads_and_integer_export_roundtrip(tmp_path: Path):
    cfg = yaml.safe_load(Path("configs/p18_qat_v4_c56.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(7)
    src = build_p18_v3_net(cfg).eval()
    qnet = FoldedQATBCWake(src, learnable_act=True, quant_w=True)
    x = torch.randn(3, 1, RING_FRAMES + 8, 32)
    qnet.eval()
    qnet.start_calib()
    qnet(x)
    qnet.finish_calib(quantile=1.0, margin=1.05)
    qnet.set_quant(quant_w=True, quant_a=True)

    # Confirm STE gradients flow through both weights and learnable ActQuant bounds.
    qnet.train()
    z, aux = qnet(x, auxiliary=True)
    loss = z.pow(2).mean() + 0.1 * aux.pow(2).mean()
    loss.backward()
    assert qnet.stem_conv.weight.grad is not None and torch.isfinite(qnet.stem_conv.weight.grad).all()
    assert qnet.blocks[0].f_dw_w.grad is not None and torch.isfinite(qnet.blocks[0].f_dw_w.grad).all()
    act_grads = [m.log_clip.grad for m in qnet.modules() if isinstance(m, ActQuant)]
    assert all(g is not None and torch.isfinite(g) for g in act_grads)

    # Export true INT8 bundle and check integer MAC + dyadic requant parity.
    # (On an untrained random CNN all logits span ~3.7e-5, so absolute/RMSE error is the well-conditioned check.)
    qnet.eval()
    npz_p = tmp_path / "int8.npz"
    json_p = tmp_path / "int8.json"
    export_integer_bundle(qnet, npz_p, json_p)
    chk = integer_forward_verify(npz_p, json_p, qnet, x)
    assert chk["max_abs_err"] < 0.005, chk
    assert chk["rmse"] < 0.002, chk
