"""CPU tests for WakeV2 (CAND-F), CacheV2 sparse parity, and exact budget compliance."""

import numpy as np
import torch

from sentinel.p14.model import Front
from sentinel.p17b.arch import CacheV2, WakeV2, estimate_v2, parity_v2


def test_wakev2_cand_f_budget_and_parity():
    net = WakeV2(
        channels=(8, 20, 40, 64, 96),
        dilations=(1, 1, 2, 4, 4),
        freq_mode="weight",
        mix_h=64,
        head_mode="mlp_diff",
        head_hidden=16,
    )
    cost = estimate_v2(net)
    assert cost["deployed"] == 29965, cost["deployed"]
    assert cost["banks_32k"] == 13, cost["banks_32k"]
    assert cost["cold"]["cycles"] <= 1_280_000, cost["cold"]
    assert cost["warm"]["cycles"] <= 1_280_000, cost["warm"]
    net.eval()
    front = Front()
    rng = np.random.default_rng(7)
    pcm = (0.1 * rng.standard_normal(49152)).astype(np.float32)
    par = parity_v2(net, front, pcm)
    assert par["ticks"] == 17
    assert par["max_error"] < 1e-5


def test_wakev2_concat_and_cache_reset():
    net = WakeV2(
        channels=(8, 20, 40, 64, 96),
        dilations=(1, 1, 2, 4, 4),
        freq_mode="concat",
        mix_h=0,
        head_mode="mlp_diff",
        head_hidden=16,
    )
    net.eval()
    cost = estimate_v2(net)
    assert cost["cold"]["cycles"] <= 1_280_000, cost["cold"]
    c = CacheV2(net)
    mel_cold = torch.randn(1, 1, 56, 32)
    mel_warm = torch.randn(1, 1, 8, 32)
    z1, _ = c.step(mel_cold, 55)
    z2, _ = c.step(mel_warm, 63)
    assert torch.isfinite(z1).all() and torch.isfinite(z2).all()
