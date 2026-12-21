import torch
from sentinel.p14.model import Residual, Cache
from sentinel.p14.precision import build, integer, fold, Grid


def test_quant():
    torch.manual_seed(7319)
    net = Residual().eval()
    x = torch.randn(3, 1, 56, 32)
    ref = net(x)
    torch.testing.assert_close(ref, fold(net)(x), rtol=0, atol=1e-5)
    q = build(net, [x, x * 0.9])
    fake = q(x)
    z, bounds = integer(q, x)
    assert len(bounds) == 12 and all(a <= b < 2**31 for a, b in bounds)
    assert (z - fake).abs().max() < 0.05
    v, _ = Cache(q).step(x[:1], 55)
    torch.testing.assert_close(v, fake[:1], atol=1e-4, rtol=0)
    m = q.blocks[0].conv.parametrizations.weight.original
    fake.square().sum().backward()
    assert m.grad.abs().max() > 0


def test_ste():
    q = Grid(0.25)
    x = torch.tensor([-0.1, 0.49, 63.74, 69.0], requires_grad=True)
    y = q(x)
    assert y.tolist() == [0.0, 0.5, 63.75, 63.75]
    y.sum().backward()
    assert x.grad.tolist() == [0.0, 1.0, 1.0, 0.0]
