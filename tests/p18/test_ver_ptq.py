"""Unit test verifying exact BN folding and INT8/UINT8 export for VerifV4/V7/V8."""

from pathlib import Path

import torch
import yaml

from sentinel.p18.ver_ptq import FoldedVerifPTQ, export_verif_int8
from sentinel.p18.verifier_v4 import build_verifier_v4


def test_verif_bn_fold_and_export(tmp_path: Path):
    cfg = yaml.safe_load(Path("configs/p18_verifier_v8_mf40_v8e75.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(3)
    v = build_verifier_v4(cfg).eval()
    for m in v.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0, 0.2)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.7, 1.3)
            m.bias.data.normal_(0, 0.1)
    fv = FoldedVerifPTQ(v).eval()
    mel = torch.randn(4, 1, int(cfg["verifier"]["mel_frames"]), 32)
    emb = torch.rand(4, 4, int(cfg["verifier"]["emb_dim"]))
    zw = torch.randn(4)
    aux = torch.randn(4, 36)
    with torch.inference_mode():
        y0 = v(mel, emb, zw, aux)
        y1 = fv(mel, emb, zw, aux)
    assert float((y0 - y1).abs().max()) < 1e-4

    fv._calib = {}
    with torch.inference_mode():
        _ = fv(mel, emb, zw, aux)
    fv.finish_calib(quantile=1.0, margin=1.05)
    man = export_verif_int8(fv, tmp_path / "v.npz", tmp_path / "v.json")
    assert man["w_int8_bytes"] == 7256
    assert man["meta_bytes"] == 2344
