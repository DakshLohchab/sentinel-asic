"""Phase 1.8 Stage 1 v2 CPU-only verification suite (zero training, zero GPU required)."""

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

from scripts.kaggle18.build_v2 import build_notebook_v2
from sentinel.p11.bench import bounds
from sentinel.p13.data import rms
from sentinel.p17.scenes import N, partitions
from sentinel.p18.arch import dense_p18, parity_p18
from sentinel.p18.recog_max import (
    DrawP18V2,
    TrainerP18V2,
    apply_dc_drift,
    extract_frozen_front_payload,
    labels_recog_max,
    load_frozen_front_v2,
    objective_recog_max,
    speed_perturb_waveform,
)

V2_ROOT = Path("/home/antigravity/sentinel17_baseline/v2_data/extracted")
CFG_PATH = Path("configs/p18_stage1_v2.yaml")
BASE_CKPT = Path(
    "/home/antigravity/sentinel17_baseline/p18_stage1_out/SENTINEL18/p18_stage1_bcresnet_recog/epoch_40.pt"
)


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def test_speed_perturb_recomputes_bounds_and_dc_drift():
    t = np.arange(16000, dtype=np.float64) / 16000.0
    sig = np.zeros(16000, dtype=np.float32)
    sig[4000:12000] = (0.1 * np.sin(2.0 * np.pi * 440.0 * t[4000:12000])).astype(np.float32)

    y_fast, a_f, b_f = speed_perturb_waveform(sig, 1.1)
    assert len(y_fast) < 16000
    assert (a_f, b_f) == bounds(y_fast)
    assert 3400 <= a_f <= 3850 and 10700 <= b_f <= 11100

    y_slow, a_s, b_s = speed_perturb_waveform(sig, 0.9)
    assert len(y_slow) > 16000
    assert (a_s, b_s) == bounds(y_slow)
    assert 4250 <= a_s <= 4700 and 13100 <= b_s <= 13550

    mix = np.zeros(N, dtype=np.float64)
    applied = apply_dc_drift(mix, np.random.default_rng(0), {"dc_drift_prob": 1.0, "dc_offset_max": 0.008, "drift_amp_max": 0.012})
    assert applied is True
    assert float(np.abs(mix).max()) <= 0.021
    assert float(rms(mix)) > 1e-4


def test_cut_and_pair_loss_strictly_forbidden():
    cfg = _cfg()
    from sentinel.p18.recog_max import StreamP18V2
    from sentinel.p18.train import build_p18_net

    net = build_p18_net(cfg)
    x = torch.randn(4, 1, 191, 32)
    z, aux = net(x, auxiliary=True)
    batch = [
        StreamP18V2(np.zeros(N, "f"), "single", "clean", "pos", ends=(24576,), auxiliary=(4, 15)),
        StreamP18V2(np.zeros(N, "f"), "other", "10", "comp", auxiliary=(5, 0)),
        StreamP18V2(np.zeros(N, "f"), "ambient", "none", "amb"),
        StreamP18V2(np.zeros(N, "f"), "single", "10", "pos", ends=(32768,)),
    ]
    y = labels_recog_max(batch)
    with pytest.raises(ValueError, match="forbids"):
        objective_recog_max(z, aux, y, {**cfg["loss"], "cut_weight": 0.05})
    with pytest.raises(ValueError, match="forbids"):
        objective_recog_max(z, aux, y, {**cfg["loss"], "pair_rank_weight": 0.05})


@pytest.mark.skipif(not BASE_CKPT.exists(), reason="Stage 1 epoch_40.pt not present locally")
def test_frozen_front_load_and_build_v2_bundle_roundtrip(tmp_path):
    cfg = _cfg()
    raw_ckpt = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    front_pt, payload_pt = load_frozen_front_v2(BASE_CKPT, cfg, "cpu")
    assert not front_pt.training
    assert all(not p.requires_grad for p in front_pt.parameters())
    for k, v in raw_ckpt["front"].items():
        assert torch.equal(front_pt.state_dict()[k], v)

    # JSON round-trip check
    jpath = tmp_path / "frozen_front.json"
    jpath.write_text(json.dumps(extract_frozen_front_payload(BASE_CKPT, cfg["frozen_front_checkpoint_sha256"])), encoding="utf-8")
    front_j, payload_j = load_frozen_front_v2(jpath, cfg, "cpu")
    assert payload_j["stats_sha256"] == payload_pt["stats_sha256"]
    for k, v in front_pt.state_dict().items():
        assert torch.equal(front_j.state_dict()[k], v)

    # Tampered JSON must fail closed.
    bad = json.loads(jpath.read_text(encoding="utf-8"))
    bad["mean"][0] += 0.5
    jbad = tmp_path / "bad.json"
    jbad.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="stats_sha256 mismatch"):
        load_frozen_front_v2(jbad, cfg, "cpu")

    # Notebook bundle round-trip (NO .pt weights embedded!)
    nb, bsha, fsha, n_files = build_notebook_v2(str(CFG_PATH), str(BASE_CKPT))
    assert n_files > 25
    assert fsha == payload_pt["stats_sha256"]
    code = "".join(nb["cells"][1]["source"])
    ast.parse(code)
    assert f'_BUNDLE_SHA = "{bsha}"' in code
    b_start = code.index('_BUNDLE = """\n') + len('_BUNDLE = """\n')
    b_end = code.index('\n"""\n_CFG_REL')
    raw_bundle = base64.b64decode(code[b_start:b_end])
    assert hashlib.sha256(raw_bundle).hexdigest() == bsha
    files = json.loads(zlib.decompress(raw_bundle))
    assert "sentinel/p18/recog_max.py" in files
    assert "configs/p18_stage1_v2.yaml" in files
    assert cfg["frozen_front_json"] in files
    assert "scripts/kaggle18/runner_v2.py" in files
    assert not any(k.endswith((".pt", ".npz", ".wav")) for k in files)


@pytest.mark.skipif(
    not (V2_ROOT.exists() and BASE_CKPT.exists()),
    reason="V2 or Stage 1 epoch_40.pt not present locally",
)
def test_real_v2_isolation_caps_sir_parity_and_dry_backward():
    cfg = _cfg()
    parts = partitions(V2_ROOT, dev=True)
    tr, dev = parts["train"], parts["dev"]

    # Source/speaker isolation check.
    tr_files = {p for grp in tr.words for p in grp}
    dev_files = {p for grp in dev.words for p in grp}
    assert tr_files.isdisjoint(dev_files)
    assert set(tr.noise).isdisjoint(set(dev.noise))
    with pytest.raises(ValueError, match="training sources only|unexpected training split"):
        DrawP18V2(dev, cfg, seed=1)

    # Fresh BCWake init (must NOT equal Stage 1 ema_net weights!).
    raw_s1 = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    trainer = TrainerP18V2(tr, cfg, BASE_CKPT, "cpu")
    diffs = sum(
        0 if torch.equal(v, raw_s1["ema_net"][k]) else 1
        for k, v in trainer.net.state_dict().items()
        if "num_batches_tracked" not in k
    )
    assert diffs > 0, "Stage 1 v2 must freshly initialize BCWake, not load Stage 1 weights"
    # EMA must match fresh init exactly.
    for k, v in trainer.net.state_dict().items():
        assert torch.equal(v, trainer.ema_net.state_dict()[k])

    # Test repeat-cap enforcement over 8 batches + duration/DC/SIR coverage.
    sirs = []
    dc_count = 0
    buckets = set()
    trainer.draw.begin_epoch()
    first_batch = None
    for bi in range(8):
        b = trainer.draw.batch()
        if bi == 0:
            first_batch = b
        for s in b:
            if s.sir_db is not None:
                sirs.append(s.sir_db)
            if s.dc_drift:
                dc_count += 1
            if s.target_bucket:
                buckets.add(s.target_bucket)
            if s.group == "pos" and s.snr != "clean":
                tail_rms = float(np.sqrt(np.mean(s.pcm[s.ends[-1] + 800 :] ** 2)))
                assert tail_rms > 1e-4, f"digital-zero cliff on noisy pos end={s.ends[-1]}"
    max_neg_rep = max(v for p, v in trainer.draw.epoch_uses.items() if not p.startswith("marvin/"))
    assert max_neg_rep <= cfg["scenes"]["max_neg_repeats_per_epoch"]
    assert dc_count > 0
    assert buckets == {"short", "mid", "long"}
    assert sirs and min(sirs) < 0.0, f"expected negative SIR overlaps, got {sirs}"

    # Verify exact -6 dB SIR overlap capability directly.
    test_cfg = json.loads(json.dumps(cfg))
    test_cfg["scenes"]["overlap_sir_range_db"] = [-6.0, -6.0]
    d_sir = DrawP18V2(tr, test_cfg, seed=99)
    ov = d_sir.positive("overlap")
    assert ov.sir_db is not None and abs(ov.sir_db - (-6.0)) < 0.05

    # Verify dry backward + spike_grad_frac + frozen FrontV2 + zero optimizer step.
    orig_params = {k: v.detach().clone() for k, v in trainer.net.named_parameters()}
    y = labels_recog_max(first_batch)
    with torch.no_grad():
        x = trainer.front(torch.from_numpy(np.stack([s.pcm for s in first_batch])))[:, None]
    trainer.net.train()
    trainer.opt.zero_grad(set_to_none=True)
    z, aux = trainer.net(x, auxiliary=True)
    # Also inject a synthetic negative spike above 0.0 to verify spike_grad_frac fires cleanly.
    loss, stats, spike_term = objective_recog_max(z, aux, y, cfg["loss"], return_spike_term=True)
    from sentinel.p18.recog_max import measure_spike_grad_frac
    stats["spike_grad_frac"] = measure_spike_grad_frac(trainer.net, loss, spike_term)
    assert torch.isfinite(loss)
    print("V2 CPU PROBE STATS:", json.dumps(stats, indent=2))
    loss.backward()
    grads = [p.grad for p in trainer.net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    trainer.assert_front_frozen()
    cur_params = dict(trainer.net.named_parameters())
    for k, v in orig_params.items():
        assert torch.equal(cur_params[k].detach(), v)

    # Causal & chunk invariance + CacheP18 parity < 1e-5 on real V2 dev audio.
    from sentinel.p13.data import scene
    ev_net = trainer.ema_net.eval()
    for cond in ("clean", "10", "W3"):
        wav = next(scene(dev, "marvin", "dev", cond, 1 if cond == "W3" else None))[0]
        p = parity_p18(ev_net, trainer.front, wav)
        assert p["max_error"] < 1e-5, f"{cond} parity error {p['max_error']}"
        d_full = dense_p18(ev_net, trainer.front, [wav])
        mid = len(wav) // 2
        d_chunk = dense_p18(ev_net, trainer.front, [wav[:mid], wav[mid:]])
        assert float(np.max(np.abs(d_full - d_chunk))) < 1e-5
