"""Phase 1.8 Conditional Endpoint Verifier CPU-only unit tests (zero training, zero GPU)."""

import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.kaggle18.build_ver import build_notebook_ver
from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.scenes import N, partitions
from sentinel.p18.verifier import (
    _build_train_speaker_pools,
    accept_score,
    aux_margin_max,
    build_verifier,
    decode_verifier_stream,
    extract_tick_features_batch,
    load_frozen_stage1,
    model_queue_service,
    objective_verifier,
)

V2_ROOT = Path("/home/antigravity/sentinel17_baseline/v2_data/extracted")
CFG_PATH = Path("configs/p18_verifier_v1.yaml")
BASE_CKPT = Path(
    "/home/antigravity/sentinel17_baseline/p18_stage1_out/SENTINEL18/p18_stage1_bcresnet_recog/epoch_40.pt"
)


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def test_verifier_shapes_params_and_loss():
    cfg = _cfg()
    ver = build_verifier(cfg)
    n_params = sum(p.numel() for p in ver.parameters())
    assert 4000 <= n_params <= 5000, f"unexpected param count {n_params}"

    mel = torch.randn(8, 24, 32)
    emb = torch.randn(8, 4, 56)
    zw = torch.randn(8)
    aux = torch.randn(8, 35)
    out = ver(mel, emb, zw, aux)
    assert out.shape == (8, 4)
    sc = accept_score(out)
    assert sc.shape == (8,) and torch.isfinite(sc).all()

    mg = aux_margin_max(aux, target_idx=21)
    assert mg.shape == (8,)

    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    w = torch.tensor([1.0, 1.0, 0.35, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    loss, st = objective_verifier(out, y, w, cfg["loss"])
    assert torch.isfinite(loss) and st["ce"] > 0 and st["margin"] > 0
    loss.backward()
    grads = [p.grad for p in ver.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_ext1_fsm_no_rearm_no_loop_and_b2b():
    # Sustained uncertain plateau with G4b sleeping at t=1 -> reserves t=1, NEVER loops!
    zw = np.array([0.0, 0.0, 0.0, 0.0, -5.0, 0.0], dtype=np.float32)
    sv = np.array([0.0, 0.0, 0.0, 0.0, -5.0, 5.0], dtype=np.float32)
    live = np.array([True, False, True, True, True, True], dtype=bool)
    wakes, st = decode_verifier_stream(
        zw, sv, live, cand_cutoff=-1.5, tau_acc=1.0, tau_lo=-1.0, tau_hi=1.0, ext1=True, gated=True
    )
    assert st["reserved_ticks"] == [1]
    assert st["max_ext_streak"] <= 1
    assert st["rearm_synthesized"] == 0
    assert wakes == [5]  # Only accepted at t=5; earlier rejections never synthesized wakes!

    # Immediate reject on tick 0 must NOT block genuine word at tick 1 (no latching on reject!).
    zw2 = np.array([0.0, 2.0], dtype=np.float32)
    sv2 = np.array([-2.0, 3.0], dtype=np.float32)
    w2, st2 = decode_verifier_stream(
        zw2, sv2, np.ones(2, bool), cand_cutoff=-1.5, tau_acc=1.0, ext1=False, gated=True
    )
    assert w2 == [1] and st2["ver_calls"] == 2

    # Queue model with Opt2a & Opt2c on synthetic ticks
    cfg = _cfg()
    q_a = model_queue_service(live, st["ver_calls_per_tick"], st["reserved_ticks"], cfg["hardware"], "opt2a")
    q_c = model_queue_service(live, st["ver_calls_per_tick"], st["reserved_ticks"], cfg["hardware"], "opt2c")
    assert q_a["drops"] == 0 and q_a["late"] == 0 and q_a["max_service_ms"] <= 128.0
    assert q_c["drops"] == 0 and q_c["late"] == 0 and q_c["max_service_ms"] <= 128.0


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="Stage 1 epoch_40.pt not present locally")
def test_causal_mel_tail_and_bundle_roundtrip():
    cfg = _cfg()
    net, front, sha, _ = load_frozen_stage1(BASE_CKPT, cfg, "cpu")
    assert sha == cfg["base_checkpoint_sha256"]
    ver = build_verifier(cfg).eval()

    # Perturbing audio strictly AFTER tick 5 sample offset must NOT alter tick 5 features or verifier output.
    rng = np.random.default_rng(7)
    x1 = (0.05 * rng.standard_normal((1, N))).astype(np.float32)
    x2 = x1.copy()
    cut = FIRST + 5 * STEP
    x2[:, cut:] += 0.5
    f1 = extract_tick_features_batch(net, front, x1, mel_frames=24, device="cpu")
    f2 = extract_tick_features_batch(net, front, x2, mel_frames=24, device="cpu")
    for k in ("z_wake", "emb", "aux", "mel_tail"):
        np.testing.assert_allclose(f1[k][0, 5], f2[k][0, 5], atol=0.0, rtol=0.0)
    with torch.inference_mode():
        v1 = ver(
            torch.from_numpy(f1["mel_tail"][0, 5:6]),
            torch.from_numpy(f1["emb"][0, 5:6]),
            torch.from_numpy(f1["z_wake"][0, 5:6]),
            torch.from_numpy(f1["aux"][0, 5:6]),
        )
        v2 = ver(
            torch.from_numpy(f2["mel_tail"][0, 5:6]),
            torch.from_numpy(f2["emb"][0, 5:6]),
            torch.from_numpy(f2["z_wake"][0, 5:6]),
            torch.from_numpy(f2["aux"][0, 5:6]),
        )
        assert torch.equal(v1, v2)

    # Notebook bundle round-trip integrity + ast.parse + embedded ckpt SHA check.
    nb, bsha, csha, n_files, ckpt_size = build_notebook_ver(str(CFG_PATH), str(BASE_CKPT))
    assert n_files > 25 and ckpt_size == BASE_CKPT.stat().st_size
    assert csha == cfg["base_checkpoint_sha256"]
    code = "".join(nb["cells"][1]["source"])
    ast.parse(code)
    assert f'_BUNDLE_SHA = "{bsha}"' in code
    assert f'_BASE_CKPT_SHA = "{csha}"' in code
    b0 = code.index('_BUNDLE = """\n') + len('_BUNDLE = """\n')
    b1 = code.index('\n"""\n_BASE_CKPT_REL')
    raw_b = base64.b64decode(code[b0:b1])
    assert hashlib.sha256(raw_b).hexdigest() == bsha
    files = json.loads(zlib.decompress(raw_b))
    assert "sentinel/p18/verifier.py" in files
    assert "configs/p18_verifier_v1.yaml" in files
    assert "scripts/kaggle18/runner_ver.py" in files
    assert not any(k.endswith((".pt", ".npz", ".wav")) for k in files)

    c0 = code.index('_BASE_CKPT_Z = """\n') + len('_BASE_CKPT_Z = """\n')
    c1 = code.index('\n"""\n_CFG_REL')
    raw_c = zlib.decompress(base64.b64decode(code[c0:c1]))
    assert hashlib.sha256(raw_c).hexdigest() == csha
    assert raw_c == BASE_CKPT.read_bytes()


@pytest.mark.skipif(not V2_ROOT.exists(), reason="V2 not present locally")
def test_miner_rejects_dev_split():
    parts = partitions(V2_ROOT, dev=True)
    with pytest.raises(ValueError, match="train partition ONLY"):
        _build_train_speaker_pools(parts["dev"])
    yes, no = _build_train_speaker_pools(parts["train"])
    assert len(yes) == 1710 and len(no) == 83133
