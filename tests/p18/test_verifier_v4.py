"""CPU unit tests for Phase 1.8 Verifier v4 (V4_9k_mel32_ord)."""

from pathlib import Path

import torch
import yaml

from sentinel.p18.verifier import objective_verifier
from sentinel.p18.verifier_v4 import build_verifier_v4


def test_verif_v4_shape_params_and_order_sensitivity():
    cfg = yaml.safe_load(Path("configs/p18_verifier_v4.yaml").read_text(encoding="utf-8"))
    ver = build_verifier_v4(cfg).eval()
    n_params = sum(p.numel() for p in ver.parameters())
    assert 6000 <= n_params <= 8000, f"Unexpected param count: {n_params}"

    torch.manual_seed(0)
    mel = torch.randn(4, 1, 32, 32)
    emb = torch.randn(4, 4, 56)
    zw = torch.randn(4)
    aux = torch.randn(4, 36)
    out1 = ver(mel, emb, zw, aux)
    assert out1.shape == (4, 4) and torch.isfinite(out1).all()

    # Reversing mel time MUST change output (ordered temporal pyramid, no global mean invariance).
    mel_rev = mel.flip(dims=[2])
    out2 = ver(mel_rev, emb, zw, aux)
    assert (out1 - out2).abs().max().item() > 1e-3

    # Backward pass finite check.
    ver.train()
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    w = torch.ones(4)
    loss, _ = objective_verifier(ver(mel, emb, zw, aux), y, w, cfg["loss"])
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in ver.parameters() if p.grad is not None)


def test_stage1_v4_config_guards():
    cfg = yaml.safe_load(Path("configs/p18_stage1_v4.yaml").read_text(encoding="utf-8"))
    assert cfg["loss"]["cut_weight"] == 0.0
    assert cfg["loss"]["pair_rank_weight"] == 0.0
    assert cfg["loss"]["spike_weight"] == 0.0
    assert cfg["arch"]["n_classes"] == 36
    assert cfg["arch"]["taps"] == [12, 8, 4, 0]


def test_verif_v4_precomputed_export_roundtrip(tmp_path):
    import numpy as np

    from sentinel.p17.evaluate import NEG, PRIMARY
    from sentinel.p18.verifier_v2 import score_precomputed_dev
    from sentinel.p18.verifier_v4 import export_4class_logits_npz

    cfg = yaml.safe_load(Path("configs/p18_verifier_v4.yaml").read_text(encoding="utf-8"))
    ver = build_verifier_v4(cfg).eval()
    streams = {}
    for c in list(PRIMARY) + list(NEG) + ["0", "-5"]:
        zw = np.array([-2.0, 0.5, 1.2, -1.0], dtype=np.float32)
        sel = np.array([1, 2], dtype=np.int64)
        streams[c] = {
            "zw": zw,
            "sel_idx": sel,
            "z_sel": zw[sel],
            "mel_tail": np.zeros((2, 32, 32), dtype=np.float16),
            "emb": np.zeros((2, 4, 56), dtype=np.float16),
            "aux": np.zeros((2, 36), dtype=np.float16),
            "live": np.ones(4, dtype=bool),
            "ends": [1000] if c in PRIMARY else [],
            "rows": [],
        }
    blk = {
        "zw": np.array([[-2.0, 0.2, -1.0]], dtype=np.float32),
        "mel_tail": np.zeros((1, 3, 32, 32), dtype=np.float16),
        "emb": np.zeros((1, 3, 4, 56), dtype=np.float16),
        "aux": np.zeros((1, 3, 36), dtype=np.float16),
        "live": np.ones((1, 3), dtype=bool),
        "meta": [{}],
        "items": [],
    }
    pre = {"streams": streams, "probes": blk, "clean_cuts": blk}
    scored = score_precomputed_dev(pre, ver, cfg, device="cpu")
    p_zw, p_sv, p_live, p_meta = scored["probes"]
    assert p_zw.shape == (1, 3) and p_sv.shape == (1, 3) and p_live.shape == (1, 3) and len(p_meta) == 1
    assert np.isfinite(p_sv[0, 1]) and np.isfinite(p_sv[0, 2]) and not np.isfinite(p_sv[0, 0])

    npz_p = tmp_path / "lg4.npz"
    export_4class_logits_npz(ver, pre, cfg, npz_p, "cpu")
    d = np.load(npz_p)
    assert d["clean_lg4"].shape == (4, 4) and np.isfinite(d["clean_lg4"][1]).all()
    assert d["probe_lg4"].shape == (1, 3, 4) and np.isfinite(d["probe_lg4"][0, 1]).all()
