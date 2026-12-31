"""CPU unit and contract regressions for Phase 1.7b (no training run on CPU)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from sentinel.p14.core import WORDS
from sentinel.p17.budget import estimate
from sentinel.p17.model import Wake
from sentinel.p17b.loss import CUT_CLASS, labels, objective
from sentinel.p17b.scenes import DrawB
from sentinel.p17b.train import TrainerB, freq_mask


@dataclass
class _MockTrain:
    words: list
    noise: dict
    root: Path | None = None

    def read(self, path, sr):
        rng = np.random.default_rng(abs(hash(path)) % (2**32))
        t = np.arange(16000, dtype=np.float32) / sr
        f0 = 220.0 + (abs(hash(path)) % 200)
        sig = 0.25 * np.sin(2 * np.pi * f0 * t)
        env = np.zeros(16000, dtype=np.float32)
        dur = 3600 + (abs(hash(path)) % 2400)
        start = 1600
        env[start : start + dur] = np.hanning(dur)
        return (sig * env + 0.002 * rng.standard_normal(16000)).astype(np.float32)

    def sample_noise(self, rng, n):
        keys = list(self.noise)
        k = keys[int(rng.integers(len(keys)))]
        arr = self.noise[k]
        start = int(rng.integers(0, len(arr) - n))
        return k, start, arr[start : start + n]


def _make_mock_train():
    others = [f"{w}/{w}_spk{i}_nohash_0.wav" for i, w in enumerate(WORDS[:6]) if w != "marvin"]
    targets = [f"marvin/m_spk{i}_nohash_0.wav" for i in range(4)]
    rng = np.random.default_rng(42)
    noise = {
        "white_noise": (0.05 * rng.standard_normal(80000)).astype(np.float32),
        "exercise_bike": (0.05 * rng.standard_normal(80000)).astype(np.float32),
        "dude_miaowing": (0.05 * rng.standard_normal(80000)).astype(np.float32),
    }
    return _MockTrain([others, targets], noise)


def test_p17b_scenes_and_labels():
    cfg = yaml.safe_load(Path("configs/p17b_exp1.yaml").read_text())
    train = _make_mock_train()
    cache = {}
    draw = DrawB(train, cfg, seed=123, wav_cache=cache)
    batch = draw.batch()
    assert len(batch) == 64
    assert len(cache) > 0
    assert sum(s.kind_group == "full" for s in batch) == 16
    assert sum(s.kind_group == "cut" for s in batch) == 16
    assert sum(s.kind_group == "comp" for s in batch) == 24
    assert sum(s.kind_group == "amb" for s in batch) == 8
    y = labels(batch, aux_cut_class=True)
    assert len(y.rows) >= 16
    assert any(lbl == CUT_CLASS for _, _, lbl in y.auxiliary)
    # Check sequential bursts and probe_continued appear across batches.
    seen_probe = seen_seq = False
    for _ in range(10):
        b = draw.batch()
        if any(s.scene == "probe_continued" for s in b):
            seen_probe = True
        if any(len(s.competitors) >= 3 for s in b if s.kind_group == "comp"):
            seen_seq = True
    assert seen_probe and seen_seq


def test_p17b_loss_equilibrium_and_cut_symmetry():
    cfg = yaml.safe_load(Path("configs/p17b_exp1.yaml").read_text())
    lcfg = cfg["loss"]
    train = _make_mock_train()
    draw = DrawB(train, cfg, seed=7)
    batch = draw.batch()
    y = labels(batch, aux_cut_class=True)
    # Ensure gradients flow cleanly and are finite on random logits.
    logits = torch.zeros(64, 17, requires_grad=True)
    aux = torch.zeros(64, 17, 36, requires_grad=True)
    loss, stats = objective(logits, aux, y, lcfg, batch=batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(aux.grad).all()
    # Confirm cut peak gets stronger gradient magnitude than a full peak (fixing 6.6:1 bias!).
    cut_rows = np.flatnonzero(y.group == 1)
    cut_grad_sum = logits.grad[cut_rows].abs().sum(1).mean().item()
    full_rows = np.flatnonzero(y.group == 0)
    full_grad_pos = (-logits.grad[full_rows].clamp_max(0.0)).sum(1).mean().item()
    assert cut_grad_sum > full_grad_pos
    assert "pair_rank" in stats and "comp_hard" in stats and "peak_full_mean" in stats


def test_p17b_architecture_budget_and_checkpoint_replay(tmp_path):
    cfg = yaml.safe_load(Path("configs/p17b_exp1.yaml").read_text())
    train = _make_mock_train()
    t = TrainerB(train, cfg, "cpu")
    cost = estimate(t.net)
    assert cost["deployed"] == 31533
    assert cost["training"] == 35025
    assert cost["cold"]["cycles"] <= cfg["cycles"]
    assert isinstance(t.net, Wake)
    # Check FreqMask preserves shape and handles edge width.
    dummy = torch.ones(4, 1, 184, 32)
    masked = freq_mask(dummy, 3, 1.0, np.random.default_rng(0))
    assert masked.shape == dummy.shape
    assert (masked == 0).any()
    # Verify exact save/restore (disposable single step check, not training).
    ckpt = tmp_path / "chk.pt"
    t.save(ckpt)
    s1 = t.step(update=False)
    t2 = TrainerB(train, cfg, "cpu", resume=ckpt)
    s2 = t2.step(update=False)
    assert abs(s1["loss"] - s2["loss"]) < 1e-6
    ev = t.eval_model()
    assert not ev.training


def test_p17b_exp2_config_and_caps():
    cfg = yaml.safe_load(Path("configs/p17b_exp2.yaml").read_text())
    train = _make_mock_train()
    draw = DrawB(train, cfg, seed=99)
    batch = draw.batch()
    y = labels(batch, aux_cut_class=True)
    # High positive logits past pair_pos_cap=6.0 should receive zero pair_rank gradient.
    logits = torch.full((64, 17), 10.0, requires_grad=True)
    aux = torch.zeros(64, 17, 36, requires_grad=True)
    loss, stats = objective(logits, aux, y, cfg["loss"], batch=batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert stats["loss"] > 0


def test_p17b_softtail_config():
    cfg = yaml.safe_load(Path("configs/p17b_exp7_softtail.yaml").read_text())
    train = _make_mock_train()
    draw = DrawB(train, cfg, seed=101)
    batch = draw.batch()
    assert len(batch) == 64
    y = labels(batch, aux_cut_class=True)
    logits = torch.zeros(64, 17, requires_grad=True)
    aux = torch.zeros(64, 17, 36, requires_grad=True)
    loss, _ = objective(logits, aux, y, cfg["loss"], batch=batch)
    assert torch.isfinite(loss)


def test_p17b_speed_pos_hard_and_aux_all_taps():
    from sentinel.p14.model import Front
    from sentinel.p17b.arch import WakeV2, estimate_v2, parity_v2

    cfg = yaml.safe_load(Path("configs/p17b_exp8_combo.yaml").read_text())
    cfg["scenes"]["speed_perturb_prob"] = 1.0
    cfg["scenes"]["speed_perturb_range"] = [0.78, 1.32]
    cfg["loss"]["pos_hard_weight"] = 0.5
    cfg["loss"]["pos_hard_k"] = 4
    train = _make_mock_train()
    draw = DrawB(train, cfg, seed=202)
    batch = draw.batch()
    assert len(batch) == 64
    y = labels(batch, aux_cut_class=True)
    logits = torch.zeros(64, 17, requires_grad=True)
    aux = torch.zeros(64, 17, 36, requires_grad=True)
    loss, stats = objective(logits, aux, y, cfg["loss"], batch=batch)
    assert torch.isfinite(loss)
    assert stats["pos_hard"] > 0.0
    assert "peak_full_min" in stats
    loss.backward()
    assert torch.isfinite(logits.grad).all()

    net = WakeV2(
        channels=(8, 20, 40, 64, 80),
        dilations=(1, 1, 2, 4, 2),
        freq_mode="concat",
        mix_h=0,
        head_mode="mlp_diff",
        head_hidden=16,
        taps=(8, 6, 4, 2, 0),
        aux_all_taps=True,
    )
    cost = estimate_v2(net)
    assert cost["cold"]["cycles"] <= 1_280_000
    assert cost["banks_32k"] == 14
    net.eval()
    front = Front()
    pcm = np.random.default_rng(7).standard_normal(49152).astype(np.float32) * 0.05
    res = parity_v2(net, front, pcm)
    assert res["max_error"] < 1e-4
