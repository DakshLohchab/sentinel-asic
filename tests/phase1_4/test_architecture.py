import torch
from sentinel.p14.model import Cache, Residual, Front, dependencies
from sentinel.p14.core import match14, WORDS, TARGET
from sentinel.p14.audit import split_causes


def test_windows():
    assert match14([2048], [0]) == {0: 0}
    assert not match14([2049], [0])
    assert match14([0], [8192]) == {0: 0}
    assert not match14([0], [8193])
    assert not match14([2048], [0], 0)
    assert match14([2048, 3000], [0, 5000]) == {0: 0, 1: 1}
    assert len(match14([1, 2], [0])) == 1
    r = split_causes([18432], [2, 0, 0, 0, 0, 0], [0, 2, 0, 0, 0, 0], 1, 1)[0]
    assert (r["cause"], r["lag_ticks"], r["lag_hops"], r["lag_samples"]) == (
        "timing_desync",
        1,
        8,
        2048,
    )


@torch.inference_mode()
def test_architecture():
    torch.manual_seed(7319)
    net = Residual().eval()
    assert (
        len(WORDS) == 35 and WORDS[TARGET] == "marvin" and net.head.out_features == 36
    )
    assert sum(p.numel() for p in net.parameters()) == 34832
    assert dependencies(net)[0] == set(range(-55, 1))
    front = Front()
    x = torch.randn(1, 49152) * 0.03
    f = front(x)[:, None]
    cache = Cache(net)
    for k in [62, 70, 78, 102, 110, 118]:
        cold = k in (62, 102)
        a = f[:, :, k - 55 : k + 1]
        expected = net(a)
        n = 56 if cold else 8
        new = front(x[:, (k + 1 - n) * 256 : (k + 2) * 256])[:, None]
        torch.testing.assert_close(new, a[:, :, -n:], atol=1e-4, rtol=0)
        y, _ = cache.step(new, k)
        torch.testing.assert_close(y, expected, atol=1e-4, rtol=0)
        assert cache.count == ([53, 25, 11, 7, 2] if cold else [8, 4, 2, 2, 1])
    y = net.pair(f)
    f[:, :, 56:] += 20
    torch.testing.assert_close(net.pair(f)[:, 0], y[:, 0], atol=1e-4, rtol=0)


def test_deadlines():
    from sentinel.p14.timing import jobs, latency, rescore

    n = Residual()
    costs = [jobs(n, c) for c in [True, False]]
    assert [j["mac"] for j in costs] == [353056, 86976]
    assert [j["frames"] for j in costs] == [56, 8]
    for parallel in (True, False):
        delays = [latency(j, parallel) for j in costs]
        r = rescore(
            [16384 + 2048 * i for i in range(50)], [True] * 50, [16384], [16384], delays
        )
        assert r["late"] == r["drops"] == 0 and r["interrupts"][0] > 16384


def test_stream():
    from sentinel.p14.stream import parity
    import numpy as np

    torch.manual_seed(7319)
    x = np.zeros(160000, "f")
    for k in [0, 100000]:
        x[k : k + 10000] = np.random.default_rng(k).normal(0, 0.05, 10000)
    r = parity(Residual().eval(), Front(), x, dict(high=-20, low=-30))
    assert r["cold"] >= 2 and len(r["wakes"]) >= 1
