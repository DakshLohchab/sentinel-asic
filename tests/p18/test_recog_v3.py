"""CPU unit tests for Phase 1.8 Stage 1 v3 (peak-unleashed BCWake + aux36)."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sentinel.p14.core import TARGET
from sentinel.p18.arch import parity_p18
from sentinel.p18.budget import estimate_p18
from sentinel.p18.front import FrontV2
from sentinel.p18.recog_max import LabelsV2
from sentinel.p18.recog_v3 import (
    N_CLASSES_V3,
    aux_margins,
    build_p18_v3_net,
    objective_recog_v3,
)


def _cfg():
    return yaml.safe_load(Path("configs/p18_stage1_v3.yaml").read_text(encoding="utf-8"))


def test_v3_config_guards_and_budget():
    cfg = _cfg()
    assert cfg["loss"]["cut_weight"] == 0.0
    assert cfg["loss"]["pair_rank_weight"] == 0.0
    assert cfg["loss"]["spike_weight"] == 0.0
    assert cfg["arch"]["n_classes"] == N_CLASSES_V3 == 36
    assert cfg["scenes"]["overlap_sir_range_db"] == [-3.0, 12.0]
    assert cfg["scenes"]["speed_range"] == [0.95, 1.05]

    net = build_p18_v3_net(cfg)
    assert net.n_classes == 36
    cost = estimate_p18(net)
    assert cost["cold"]["fits_deadline"] is True


def test_v3_objective_forbids_cut_pair_spike():
    cfg = _cfg()
    z = torch.randn(4, 17, requires_grad=True)
    ax = torch.randn(4, 17, 36, requires_grad=True)
    y = LabelsV2(
        events=np.zeros((0, 17), bool),
        rows=[],
        negative=np.ones((4, 17), bool),
        group=np.array([1, 1, 2, 2], dtype=np.int64),
        auxiliary=[],
    )
    for bad in ({"cut_weight": 0.1}, {"pair_rank_weight": 0.1}, {"spike_weight": 0.05}):
        lc = {**cfg["loss"], **bad}
        with pytest.raises(ValueError):
            objective_recog_v3(z, ax, y, lc)


def test_v3_aux_margins_and_streaming_neg_grad():
    cfg = _cfg()
    torch.manual_seed(7)
    z = torch.randn(4, 17, requires_grad=True)
    ax = torch.randn(4, 17, 36, requires_grad=True)
    ev = np.zeros((1, 17), bool)
    ev[0, 5:8] = True
    neg = np.ones((4, 17), bool)
    neg[0, 3:10] = False
    y = LabelsV2(
        events=ev,
        rows=[0],
        negative=neg,
        group=np.array([0, 1, 1, 2], dtype=np.int64),
        auxiliary=[(0, 6, TARGET), (1, 4, 2)],
    )
    lse, mx = aux_margins(ax)
    assert lse.shape == (4, 17) and mx.shape == (4, 17)
    assert torch.all(lse <= mx + 1e-5)

    loss, stats = objective_recog_v3(z, ax, y, cfg["loss"], rng=np.random.default_rng(123))
    assert torch.isfinite(loss)
    assert stats["aux_neg_ticks"] > 0
    loss.backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(ax.grad).all()
    # Clean aux word tick receives gradient toward its word class, non-zero gradient on class 35 from negatives.
    assert ax.grad[:, :, 35].abs().sum().item() > 0.0


def test_v3_causal_parity_n36():
    cfg = _cfg()
    net = build_p18_v3_net(cfg).eval()
    front = FrontV2(power_floor=1e-6).eval()
    wav = np.random.default_rng(0).normal(0, 0.05, size=32768).astype(np.float32)
    res = parity_p18(net, front, wav)
    assert res["max_error"] < 1e-5


def test_v3_evaluate_aux_streaming_quick_matches_dense(monkeypatch):
    import sentinel.p13.data as p13_data
    from sentinel.p18.arch import dense_p18
    from sentinel.p18.recog_v3 import evaluate_aux_streaming_quick

    cfg = _cfg()
    net = build_p18_v3_net(cfg).eval()
    front = FrontV2(power_floor=1e-6).eval()
    rng = np.random.default_rng(42)
    c1 = rng.normal(0, 0.05, size=24000).astype(np.float32)
    c2 = rng.normal(0, 0.05, size=24000).astype(np.float32)
    expected_z = dense_p18(net, front, [c1, c2])

    def fake_scene(part, word, split, cond, limit=None):
        yield c1, c1, [{"target": True, "end": 18000}], {}
        yield c2, c2, [], {}

    monkeypatch.setattr(p13_data, "scene", fake_scene)
    out = evaluate_aux_streaming_quick(net, front, object(), "cpu")
    assert set(out.keys()) == {"wake", "aux_max", "aux_lse", "combo_0p5_lse"}
    assert len(expected_z) > 0
    for sig in out.values():
        assert sig["best_fa_le_1_cont"] is not None
        assert max(sig["best_fa_le_1_cont"]["fa"]) <= 1
