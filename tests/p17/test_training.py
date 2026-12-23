import pytest
import torch

from .test_scenes import Synthetic


def test_optimizer_front_and_sampler_resume_bitwise(tmp_path):
    from sentinel.p17.train import Trainer, rate

    t = Trainer(Synthetic(), "cpu")
    assert torch.isfinite(t.front.std).all() and t.front.std.min() > 0
    mean = t.front.mean.clone()
    weights = [
        t.net.wake.weight.clone(),
        t.net.head.weight.clone(),
        t.net.blocks[0].conv.weight.clone(),
    ]
    loss = t.step()
    assert 0 < loss < 100
    for w, layer in zip(
        weights, (t.net.wake, t.net.head, t.net.blocks[0].conv), strict=True
    ):
        assert not torch.equal(w, layer.weight)
    assert torch.equal(mean, t.front.mean)
    path = tmp_path / "restart.pt"
    t.save(path)
    expected = t.step()
    u = Trainer(Synthetic(), "cpu", path)
    assert u.updates == 1 and u.step() == expected
    assert all(
        torch.equal(v, t.net.state_dict()[k]) for k, v in u.net.state_dict().items()
    )
    assert (
        rate(1) == pytest.approx(0.0005)
        and rate(5) == 0.0025
        and rate(60) == pytest.approx(0.000025)
    )
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError):
        Trainer(Synthetic(), "cpu", path)


def test_no_implicit_fit(tmp_path):
    from sentinel.p17.train import fit

    with pytest.raises(PermissionError):
        fit(tmp_path, tmp_path)
    with pytest.raises(RuntimeError, match="CUDA"):
        fit(tmp_path, tmp_path, authorized=True, hours=8)


def test_count_all_negative_tails():
    from sentinel.p17.loss import TIMES, labels
    from sentinel.p17.scenes import Draw

    s = Draw(Synthetic(), 7319).batch()
    masks = labels(s)
    for i in range(16, 64):
        assert masks.negative[i].all()
        for _, b, _ in s[i].competitors:
            assert sum((TIMES >= b + 4096) & (TIMES <= b + 12288)) >= 4
