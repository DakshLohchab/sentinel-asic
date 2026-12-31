"""Phase 1.8 CPU-only verification suite (zero training, zero GPU required)."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts.kaggle18.build import build_notebook
from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.scenes import N, partitions
from sentinel.p18.arch import (
    RING_FRAMES,
    CacheP18,
    dense_p18,
    dependencies_p18,
    parity_p18,
)
from sentinel.p18.budget import estimate_p18, verify_schedule_patterns
from sentinel.p18.evaluate import isolated_both_heads, supplementary_tiers
from sentinel.p18.front import FrontV2
from sentinel.p18.loss import labels_p18, objective_stage1
from sentinel.p18.scenes import DrawP18, clear_window_p18
from sentinel.p18.train import build_p18_net

V2_ROOT = Path("/home/antigravity/sentinel17_baseline/v2_data/extracted")
CFG_PATH = Path("configs/p18_stage1.yaml")


def _cfg():
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def test_rf_math_and_dependency_causality():
    cfg = _cfg()
    net = build_p18_net(cfg).eval()
    graph = dependencies_p18(net)
    assert net.rf_frames == 63
    assert RING_FRAMES == 63
    assert net.extra_left == 0
    assert min(graph[0]) == -(net.rf_frames - 1)
    assert max(graph[0]) == 0
    assert all(k <= 0 for lvl in graph for k in lvl)

    # Perturbation test: tick 0 consumes Mel frames [0..62]; tick 1 consumes [8..70].
    torch.manual_seed(0)
    x = torch.randn(1, 1, 80, 32)
    with torch.inference_mode():
        y0 = net(x)
        # Future frames (>62) must NOT affect tick 0.
        x_fut = x.clone()
        x_fut[:, :, 63:, :] += 10.0
        y_fut = net(x_fut)
        assert torch.allclose(y0[:, 0], y_fut[:, 0], atol=0.0, rtol=0.0)
        # Frames strictly older than RF for tick 1 (<8) must NOT affect tick 1.
        x_old = x.clone()
        x_old[:, :, :8, :] += 10.0
        y_old = net(x_old)
        assert torch.allclose(y0[:, 1], y_old[:, 1], atol=0.0, rtol=0.0)
    # Exact autograd Jacobian support proof: tick 1 touches ALL 63 frames [8..70] and zero outside.
    xg = x.clone().requires_grad_(True)
    net(xg)[:, 1].sum().backward()
    nz = (xg.grad[0, 0].abs().sum(dim=-1) > 0).nonzero().squeeze(-1).tolist()
    assert nz[0] == 8 and nz[-1] == 70 and len(nz) == 63


def test_cache_dense_parity_and_chunk_invariance():
    cfg = _cfg()
    torch.manual_seed(7)
    net = build_p18_net(cfg).eval()
    front = FrontV2(power_floor=1e-6).eval()
    front.mean.fill_(-5.0)
    front.std.fill_(3.0)

    rng = np.random.default_rng(123)
    # Alternating silence and bursts to exercise cold starts, warm runs, and sleep resets.
    audio = np.zeros(N, dtype=np.float32)
    audio[4000:26000] = (0.15 * rng.standard_normal(22000)).astype(np.float32)
    audio[31000:47000] = (0.20 * rng.standard_normal(16000)).astype(np.float32)

    res = parity_p18(net, front, audio)
    assert res["ticks"] == len(range(FIRST, N + 1, STEP))
    assert res["gated_ticks"] > 0
    assert res["max_error"] < 1e-5

    # Chunk-boundary invariance for dense_p18.
    d_full = dense_p18(net, front, [audio])
    d_chunk = dense_p18(net, front, [audio[:19000], audio[19000:35000], audio[35000:]])
    assert np.allclose(d_full, d_chunk, atol=1e-5)

    # Direct CacheP18 step-by-step check on continuous mel input.
    mel = front(torch.as_tensor(audio))[None, None]
    cache = CacheP18(net)
    with torch.inference_mode():
        dense_z = net(mel)[0]
        for i in range(dense_z.shape[0]):
            t = 62 + i * 8
            if i == 0:
                z_s, _ = cache.step(mel[:, :, t - 62 : t + 1, :], t)
            else:
                z_s, _ = cache.step(mel[:, :, t - 7 : t + 1, :], t)
            assert abs(float(z_s.item()) - float(dense_z[i].item())) < 1e-5


def test_hardware_budget_and_queue_patterns():
    net = build_p18_net(_cfg())
    cost = estimate_p18(net)
    assert cost["deployed"] == 28881
    assert cost["training"] == 30876
    assert cost["rf_frames"] == 63
    assert cost["rf_ms"] == 1008.0
    assert cost["s_cache_enabled"] is True
    assert cost["slots_1d_total"] == 4172
    assert cost["slots_2d_total"] == 12496
    assert cost["s_cache_bytes_saved"] == 8324
    assert cost["ssn_unrolled_fdw_extra_bytes"] == 636
    assert cost["int8_est_bytes_total"] == 78985
    assert cost["int8_est_bytes_with_unrolled_ssn"] == 79621
    assert cost["int8_est_slack_bytes"] == 19319
    assert cost["int8_est_banks_packed"] <= 3
    # Honest 1-MAC @ 10 MHz baseline misses 128 ms deadline.
    assert cost["cold_1mac_10mhz"]["cycles"] == 1325407
    assert cost["cold_1mac_10mhz"]["fits_deadline"] is False
    assert cost["cold_1mac_10mhz_conservative"]["cycles"] == 1372270
    assert cost["cold_1mac_10mhz_conservative"]["fits_deadline"] is False
    # Opt2a (2-MAC @ 10 MHz) and Opt2c (1-MAC @ 12 MHz) both clear deadline (fused & cons).
    assert cost["cold"]["profile"] == "opt2a_2mac_10mhz_fused"
    assert cost["cold"]["cycles"] == 1150615
    assert cost["cold"]["fits_deadline"] is True
    assert cost["cold"]["conservative_cycles"] == 1197479
    assert cost["cold"]["conservative_fits_deadline"] is True
    assert cost["warm"]["fits_deadline"] is True
    assert cost["opt2c_1mac_12mhz"]["cold_fused"]["fits_deadline"] is True
    assert cost["opt2c_1mac_12mhz"]["cold_conservative"]["fits_deadline"] is True
    # 2D cache fallback stays accessible when requested.
    cost_2d = estimate_p18(net, use_s_cache=False)
    assert cost_2d["s_cache_enabled"] is False
    assert sum(cost_2d["slots"]) == 12496
    q = verify_schedule_patterns(cost, n_ticks=28118)
    for name, st in q.items():
        assert st["drops"] == 0, f"{name} dropped jobs"
        assert st["late"] == 0, f"{name} late jobs"


def test_front_v2_active_norm_prevents_crush():
    front = FrontV2(power_floor=1e-6)
    rng = np.random.default_rng(1)
    # Mix 50% digital zero + 50% active speech-like audio.
    pcm = np.zeros((32, N), dtype=np.float32)
    pcm[:16] = (0.08 * rng.standard_normal((16, N))).astype(np.float32)
    st = front.fit_active(torch.from_numpy(pcm))
    assert 0.45 <= st["active_frac"] <= 0.55
    assert st["std_med"] < 4.0  # NOT crushed to ~15 bits!
    # Causal check: changing tail samples does not affect early frames.
    x = torch.from_numpy(pcm[0])
    x2 = x.clone()
    x2[16384:] += 1.0
    assert torch.allclose(front(x)[:63], front(x2)[:63], atol=0.0, rtol=0.0)


def test_stage1_loss_forbids_cut_and_pair_rank_and_has_finite_grads():
    cfg = _cfg()
    net = build_p18_net(cfg)
    x = torch.randn(4, 1, 191, 32)
    z, aux = net(x, auxiliary=True)
    # Build minimal dummy LabelsP18 batch.
    from sentinel.p18.scenes import StreamP18
    batch = [
        StreamP18(np.zeros(N, "f"), "single", "clean", "pos", ends=(24576,), auxiliary=(4, 21)),
        StreamP18(np.zeros(N, "f"), "other", "10", "comp", auxiliary=(5, 0)),
        StreamP18(np.zeros(N, "f"), "ambient", "none", "amb"),
        StreamP18(np.zeros(N, "f"), "single", "10", "pos", ends=(32768,)),
    ]
    y = labels_p18(batch)
    with pytest.raises(ValueError, match="forbids"):
        objective_stage1(z, aux, y, {**cfg["loss"], "cut_weight": 0.1})
    with pytest.raises(ValueError, match="forbids"):
        objective_stage1(z, aux, y, {**cfg["loss"], "pair_rank_weight": 0.1})
    loss, stats = objective_stage1(z, aux, y, cfg["loss"])
    assert torch.isfinite(loss)
    assert stats["events"] == 2
    assert stats["aux"] == 2
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_clear_window_alignment():
    # Utterance fully inside tick 0 [0, 16384]
    assert clear_window_p18(1000, 14000, 21) == (0, 21)
    # Utterance straddling start of tick 0 (starts at 0, ends at 16384)
    assert clear_window_p18(0, 16384, 21) == (0, 21)
    # Utterance longer than 16384 cannot sit inside one tick
    assert clear_window_p18(0, 20000, 21) is None


def test_kaggle18_notebook_bundle_integrity(tmp_path):
    nb, sha, n_files = build_notebook(str(CFG_PATH))
    assert n_files > 20
    code = "".join(nb["cells"][1]["source"])
    assert f'_BUNDLE_SHA = "{sha}"' in code
    start = code.index('_BUNDLE = """\n') + len('_BUNDLE = """\n')
    end = code.index('\n"""\n_CFG_REL')
    raw = base64.b64decode(code[start:end])
    assert hashlib.sha256(raw).hexdigest() == sha
    files = json.loads(zlib.decompress(raw))
    assert "sentinel/p18/arch.py" in files
    assert "configs/p18_stage1.yaml" in files
    assert "scripts/kaggle18/runner.py" in files
    # Confirm no private data or weights were bundled.
    assert not any(k.endswith((".pt", ".npz", ".wav")) for k in files)


def test_supplementary_tiers_preserves_counts():
    # Synthetic 3-source probe check
    pz = np.array([
        [5.0, 0.0], [5.0, 0.0], [5.0, 0.0],  # unambiguous incomplete
        [5.0, 0.0], [5.0, 0.0], [0.0, 0.0],  # faint tail
        [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],  # empty prefix
    ], dtype=np.float32)
    meta = []
    for p, m in [
        ("a.wav", {"remaining": 4000, "cut_samples": 3200, "removed_rms": 0.05}),
        ("b.wav", {"remaining": 6000, "cut_samples": 2800, "removed_rms": 0.006}),
        ("c.wav", {"remaining": 0, "cut_samples": 1600, "removed_rms": 0.07}),
    ]:
        for c in ("silence", "noise", "speech"):
            meta.append({"path": p, "context": c, "kind": "cut", "meta": m})
    t = supplementary_tiers((pz, np.ones_like(pz, bool), meta), cutoff=2.0)
    assert t["unambiguous_incomplete"] == {"sources": 1, "aborted_triggered": 1, "continued_triggered": 1}
    assert t["faint_tail_lt_noise"] == {"sources": 1, "aborted_triggered": 1, "continued_triggered": 0}
    assert t["empty_prefix"] == {"sources": 1, "aborted_triggered": 0, "continued_triggered": 0}


@pytest.mark.skipif(not V2_ROOT.exists(), reason="Speech Commands V2 not extracted locally")
def test_real_v2_leakage_parity_and_no_digital_zero_cliff():
    cfg = _cfg()
    parts = partitions(V2_ROOT, dev=True)
    tr, dev = parts["train"], parts["dev"]

    # Zero overlap in files or speakers between train and dev.
    tr_files = {p for grp in tr.words for p in grp}
    dev_files = {p for grp in dev.words for p in grp}
    assert tr_files.isdisjoint(dev_files)
    assert set(tr.noise).isdisjoint(set(dev.noise))

    # DrawP18 must reject dev split immediately!
    with pytest.raises(ValueError, match="training sources only|unexpected training split"):
        DrawP18(dev, cfg, seed=1)

    # Check continuous noise bed (no digital zero cliff at t=end on non-clean positives)
    draw = DrawP18(tr, cfg, seed=2026)
    batch = draw.batch()
    noisy_pos = [s for s in batch if s.group == "pos" and s.snr != "clean"]
    assert noisy_pos
    for s in noisy_pos:
        tail_rms = float(np.sqrt(np.mean(s.pcm[s.ends[-1] + 800 :] ** 2)))
        assert tail_rms > 1e-4, f"digital-zero cliff detected after end={s.ends[-1]}"

    # Parity on real V2 dev audio + dual-head isolated sanity check
    net = build_p18_net(cfg).eval()
    front = FrontV2(power_floor=1e-6).eval()
    front.fit_active(torch.from_numpy(np.stack([s.pcm for s in batch[:16]])))
    from sentinel.p13.data import scene
    for cond in ("clean", "10", "W3"):
        x = next(scene(dev, "marvin", "dev", cond, 1 if cond == "W3" else None))[0]
        p = parity_p18(net, front, x)
        assert p["max_error"] < 1e-5, f"{cond} parity error {p['max_error']}"
    iso = isolated_both_heads(net, front, dev, cutoff=0.0)
    assert "isolated_aux_top1" in iso and "isolated_wake_ge_0" in iso
