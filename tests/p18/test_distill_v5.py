"""CPU unit tests for Phase 1.8 Stage 1 v5 2-teacher distillation."""

from pathlib import Path

import torch
import yaml

from sentinel.p18.distill_v5 import distill_loss_terms


def test_v5_config_and_kd_terms():
    cfg = yaml.safe_load(Path("configs/p18_distill_v5.yaml").read_text(encoding="utf-8"))
    assert cfg["loss"]["cut_weight"] == 0.0
    assert cfg["loss"]["pair_rank_weight"] == 0.0
    assert cfg["loss"]["spike_weight"] == 0.0
    assert cfg["arch"]["n_classes"] == 36

    z_s = torch.randn(4, 17, requires_grad=True)
    aux_s = torch.randn(4, 17, 36, requires_grad=True)
    z_t = torch.randn(4, 17)
    aux_t = torch.randn(4, 17, 36)
    wk, ak = distill_loss_terms(z_s, aux_s, z_t, aux_t, cfg["loss"])
    assert torch.isfinite(wk) and torch.isfinite(ak)
    (wk + ak).backward()
    assert torch.isfinite(z_s.grad).all() and torch.isfinite(aux_s.grad).all()
