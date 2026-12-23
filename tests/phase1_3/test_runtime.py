import torch
import numpy as np
from sentinel.p13.evaluate import scores, closed, odds
from sentinel.p13.model import Reference, Front
from sentinel.p13.timing import costs, service
from sentinel.p12.network import CNN, Cache
from sentinel.p13.score import decode


@torch.no_grad()
def test_reference():
    torch.manual_seed(23)
    net = Reference().eval()
    front = Front()
    x = np.random.default_rng(77).normal(size=60024).astype("f")
    a = scores([x], net, front, 5)
    b = scores([x[:15], x[15:35325], x[35325:]], net, front, 5)
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=0)
    z = x.copy()
    z[26624:] = 0
    np.testing.assert_allclose(a[:6], scores([z], net, front, 5)[:6], atol=1e-4, rtol=0)
    c = Cache(net)
    for i in range(6):
        t = 16384 + i * 2048
        raw = x[t - (16384 if not i else 2304) : t]
        logits, _ = c.update(front(torch.from_numpy(raw))[None, None], 62 + 8 * i)
        expected = net(front(torch.from_numpy(x[t - 16384 : t]))[None, None])
        torch.testing.assert_close(logits, expected, rtol=0, atol=1e-4)


def test_closed_loop():
    policy = dict(high=5, medium=2)
    z = np.array([3.0, 0.0, 3.0, 0.0, 0.0, 5.0, 6.0])
    live = np.zeros(64 + 8 * (len(z) - 1), bool)
    live[:64] = True
    d, stats = closed(z, live, policy)
    assert d.wakes == [20480] and stats["forced_frames"] == 16
    assert closed(z, np.ones_like(live), policy)[0].wakes == decode(z, policy).wakes
    assert closed(z, np.zeros_like(live), policy)[1]["fft"] == 0


def test_work():
    assert [r["mac"] for r in costs(CNN())] == [526368, 97440]
    assert costs(Reference())[0]["mac"] > 526368
    assert service([16384, 18432, 20480], [True, False, False], [4000000, 100])[2][
        "dropped"
    ]
