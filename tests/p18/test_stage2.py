"""Phase 1.8 Stage 2a CPU-only unit tests (zero training, zero GPU required)."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.kaggle18.build_s2 import build_notebook_s2
from sentinel.p17.scenes import partitions
from sentinel.p18.stage2 import (
    DrawP18S2,
    TrainerP18S2,
    labels_stage2,
    load_stage1_init,
    objective_stage2,
)

V2_ROOT = Path("/home/antigravity/sentinel17_baseline/v2_data/extracted")
CFG_PATH = Path("configs/p18_stage2a.yaml")
BASE_CKPT = Path(
    "/home/antigravity/sentinel17_baseline/p18_stage1_out/SENTINEL18/p18_stage1_bcresnet_recog/epoch_40.pt"
)


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="Stage 1 epoch_40.pt not present locally")
def test_load_stage1_ema_and_frozen_front():
    cfg = _cfg()
    expected_sha = BASE_CKPT.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    assert expected_sha == cfg["base_checkpoint_sha256"]

    raw_ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    net, front, actual_sha, front_stats = load_stage1_init(BASE_CKPT, cfg, "cpu")
    assert actual_sha == expected_sha
    assert front_stats["active_frames"] > 0
    assert not front.training
    assert all(not p.requires_grad for p in front.parameters())

    # Exact tensor equality against Stage 1 ema_net and front.
    for k, v in raw_ckpt["ema_net"].items():
        assert torch.equal(net.state_dict()[k], v), f"ema_net mismatch on {k}"
    for k, v in raw_ckpt["front"].items():
        assert torch.equal(front.state_dict()[k], v), f"front mismatch on {k}"

    # Wrong SHA-256 must fail closed.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_stage1_init(BASE_CKPT, cfg, "cpu", expected_sha="0" * 64)


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="Stage 1 epoch_40.pt not present locally")
def test_build_s2_notebook_bundle_roundtrip():
    cfg = _cfg()
    nb, bsha, csha, n_files, ckpt_size = build_notebook_s2(str(CFG_PATH), str(BASE_CKPT))
    assert n_files > 25
    assert ckpt_size == BASE_CKPT.stat().st_size
    assert csha == cfg["base_checkpoint_sha256"]

    code = "".join(nb["cells"][1]["source"])
    import ast
    ast.parse(code)
    assert f'_BUNDLE_SHA = "{bsha}"' in code
    assert f'_BASE_CKPT_SHA = "{csha}"' in code

    b_start = code.index('_BUNDLE = """\n') + len('_BUNDLE = """\n')
    b_end = code.index('\n"""\n_BASE_CKPT_REL')
    raw_bundle = base64.b64decode(code[b_start:b_end])
    assert hashlib.sha256(raw_bundle).hexdigest() == bsha
    files = json.loads(zlib.decompress(raw_bundle))
    assert "sentinel/p18/stage2.py" in files
    assert "configs/p18_stage2a.yaml" in files
    assert "scripts/kaggle18/runner_s2.py" in files
    assert "results/phase1_3/partitions.json" in files
    assert not any(k.endswith((".pt", ".npz", ".wav")) for k in files)

    c_start = code.index('_BASE_CKPT_B64 = """\n') + len('_BASE_CKPT_B64 = """\n')
    c_end = code.index('\n"""\n_CFG_REL')
    raw_ckpt = base64.b64decode(code[c_start:c_end])
    assert hashlib.sha256(raw_ckpt).hexdigest() == csha
    assert raw_ckpt == BASE_CKPT.read_bytes()


@pytest.mark.skipif(
    not (V2_ROOT.exists() and BASE_CKPT.exists()),
    reason="V2 or Stage 1 epoch_40.pt not present locally",
)
def test_real_v2_leakage_cut_pairs_loss_share_and_dry_backward():
    cfg = _cfg()
    parts = partitions(V2_ROOT, dev=True)
    tr, dev = parts["train"], parts["dev"]

    # Zero train/dev leakage.
    tr_files = {p for grp in tr.words for p in grp}
    dev_files = {p for grp in dev.words for p in grp}
    assert tr_files.isdisjoint(dev_files)
    assert set(tr.noise).isdisjoint(set(dev.noise))
    with pytest.raises(ValueError, match="training sources only|unexpected training split"):
        DrawP18S2(dev, cfg, seed=1)

    trainer = TrainerP18S2(tr, cfg, BASE_CKPT, "cpu")
    orig_params = {k: v.detach().clone() for k, v in trainer.net.named_parameters()}

    # Inspect a real batch for composition, continuous-bed no-cliff invariant, and cut gating.
    batch = trainer.draw.batch()
    assert len(batch) == 64
    assert sum(s.group == "pos" for s in batch) == 20
    assert sum(s.group == "cut" for s in batch) == 12
    assert sum(s.group == "comp" for s in batch) == 26
    assert sum(s.group == "amb" for s in batch) == 6

    noisy_cuts = [s for s in batch if s.group == "cut" and s.snr != "clean"]
    assert noisy_cuts
    for s in noisy_cuts:
        tail_rms = float(np.sqrt(np.mean(s.pcm[s.ends[-1] + 800 :] ** 2)))
        assert tail_rms > 1e-4, f"digital-zero cliff on noisy cut end={s.ends[-1]}"
    noisy_pos = [s for s in batch if s.group == "pos" and s.snr != "clean"]
    assert noisy_pos
    for s in noisy_pos:
        tail_rms = float(np.sqrt(np.mean(s.pcm[s.ends[-1] + 800 :] ** 2)))
        assert tail_rms > 1e-4, f"digital-zero cliff on noisy pos end={s.ends[-1]}"
    clean_singles = [
        s for s in batch
        if s.group == "pos" and s.scene == "single" and s.snr == "clean" and not s.competitors
    ]
    for s in clean_singles:
        pre_rms = float(np.sqrt(np.mean(s.pcm[max(0, s.ends[-1] - 3200) : s.ends[-1]] ** 2)))
        assert pre_rms > 1e-3, f"misaligned target endpoint on {s.targets} end={s.ends[-1]}"

    # Dry forward/backward probe (NO optimizer step!).
    y = labels_stage2(batch)
    assert all(0 <= cls_id < 35 for _, _, cls_id in y.auxiliary)
    with torch.no_grad():
        x = trainer.front(torch.from_numpy(np.stack([s.pcm for s in batch])))[:, None]
    trainer.net.train()
    trainer.opt.zero_grad(set_to_none=True)
    z, aux = trainer.net(x, auxiliary=True)
    loss, stats = objective_stage2(z, aux, y, cfg["loss"])
    assert torch.isfinite(loss)
    print("CPU PROBE STATS:", json.dumps(stats, indent=2))
    assert stats["cut_share_frac"] < 0.45, f"cut share too high: {stats['cut_share_frac']:.4f}"

    loss.backward()
    grads = [p.grad for p in trainer.net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    trainer.assert_front_frozen()
    # Confirm zero optimizer step occurred (all trainable parameters untouched).
    cur_params = dict(trainer.net.named_parameters())
    for k, v in orig_params.items():
        assert torch.equal(cur_params[k].detach(), v)
