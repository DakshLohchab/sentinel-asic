import numpy as np
import pytest
import torch

from sentinel.p13.gate import arm, features
from sentinel.p14.model import Front, Residual


def test_ordered_readout_tied_weights_and_gap_cache():
    from sentinel.p17.model import Cache, Wake

    torch.manual_seed(42)
    m = Wake().eval()
    assert sum(p.numel() for p in m.parameters()) == 35025
    assert (
        sum(p.numel() for k, p in m.named_parameters() if not k.startswith("head."))
        == 31533
    )
    x = torch.randn(1, 1, 88, 32)
    h = m.encode(x)[:, ::8]
    pairs = m.pair(x)
    torch.testing.assert_close(pairs[:, :, :96], h[:, :-1])
    torch.testing.assert_close(pairs[:, :, 96:], h[:, 1:])
    with torch.no_grad():
        m.wake.weight.copy_(m.head.weight[:1].repeat(1, 2) / 2)
        m.wake.bias.copy_(m.head.bias[:1])
    torch.testing.assert_close(m(x), m.head(Residual.pair(m, x))[..., 0])
    cache = Cache(m)
    for i in (0, 1, 2, 4):
        end = 56 + 8 * i
        cold = i in (0, 4)
        z, ordered = cache.step(x[:, :, end - (56 if cold else 8) : end], end - 1)
        assert sorted(cache.store[0]) == list(range(end - 56, end))
        torch.testing.assert_close(ordered, pairs[:, i], rtol=0, atol=1.0e-4)
        torch.testing.assert_close(z, m(x)[:, i], rtol=0, atol=1.0e-4)
    with pytest.raises(ValueError):
        cache.step(x[:, :, :8], 103)
    with pytest.raises(ValueError):
        Cache(m.train())


def test_eval_future_independence_and_real_clock():
    from sentinel.p17.model import Wake, dense, stream

    torch.manual_seed(7319)
    net = Wake().eval()
    front = Front()
    x = torch.randn(2, 49152) * 0.02
    front.fit(x[:, 1792:])
    z = net(front(x[:, 1792:])[:, None])
    assert z.shape == (2, 17)
    x[:, 24576:] = torch.randn_like(x[:, 24576:])
    torch.testing.assert_close(
        z[:, :5], net(front(x[:, 1792:])[:, None])[:, :5], atol=1e-5, rtol=0
    )
    pcm = x[0].numpy()
    a = dense(net, front, [pcm])
    chunks = np.split(pcm, [7, 1000, 18000, 35601, 49151])
    np.testing.assert_allclose(a, dense(net, front, chunks), atol=1e-4, rtol=0)
    active = np.ones(192, bool)
    active[86] = False  # brief non-tick sleep still discards stale features
    active[111:121] = False
    rows = stream(net, front, chunks, active)
    assert [r.index for r in rows if r.cold] == [0, 3, 8]
    for row in rows:
        assert abs(row.score - a[row.index]) < 1e-4


def test_sleep_never_calls_neural_or_fft_and_chunked_gate():
    from sentinel.p17.model import Wake, activity, stream

    x = np.zeros(49152, "f")
    assert stream(None, None, [x]) == []
    x[21100:27000] = np.random.default_rng(1).normal(size=5900) * 0.1
    chunks = np.split(x, [20, 20813, 24576])
    expected = arm(features([x]), "G4b_fixed")[0]
    assert np.array_equal(activity(chunks), expected)
    net = Wake().eval()
    front = Front()
    rows = stream(net, front, chunks)
    assert [r.index for r in rows] == np.flatnonzero(expected[63::8]).tolist()
    assert rows == stream(net, front, [x])
