import numpy as np
import pytest
import torch
from torch.nn.functional import softplus

from sentinel.p17.scenes import Stream


def sample(*ends, aux=None):
    return Stream(np.empty(0), "test", "clean", ends=ends, auxiliary=aux)


def test_exact_shoulders_boundary_nearest_tie_and_empty_positive():
    from sentinel.p17.loss import labels

    y = labels([sample(20480), sample(16384, 20480), sample(40960)])
    assert np.flatnonzero(y.negative[0]).tolist() == [0, *range(7, 17)]
    assert np.flatnonzero(y.events[0]).tolist() == [2, 3, 4]
    assert np.flatnonzero(y.events[1]).tolist() == [0, 1]
    assert np.flatnonzero(y.events[2]).tolist() == [2, 3, 4]
    assert np.flatnonzero(y.events[3]).tolist() == [12, 13, 14]
    with pytest.raises(ValueError):
        labels([sample(16384, 16384)])
    with pytest.raises(ValueError):
        labels([sample(49153)])


def test_all_ticks_equal_stream_weight_one_hard_tick_aux_and_gradients():
    from sentinel.p17.loss import labels, objective

    batch = [sample(16384, 32768), sample(aux=(2, 4))]
    x = torch.zeros(2, 17, requires_grad=True)
    with torch.no_grad():
        x[0, 1] = 2
        x[0, 8] = 1
        x[1, -1] = 3
    aux = torch.zeros(2, 17, 36, requires_grad=True)
    loss, log = objective(x, aux, labels(batch))
    a, b, c, d = softplus(torch.tensor([0.0, -2.0, -1.0, 3.0]))
    expected = (b + c) / 2 + (a + (16 * a + d) / 34 + d / 2) / 2 + 0.25 * np.log(36.0)
    assert float(loss.detach()) == pytest.approx(float(expected))
    assert log["skipped"] == 0
    loss.backward()
    assert x.grad[0, 1] < 0 and x.grad[0, 8] < 0 and x.grad[0, 2] == 0
    assert torch.all(x.grad[1] > 0) and x.grad[1, -1] > x.grad[1, 0]
    assert aux.grad[1, 2, 4] < 0 and int(aux.grad.count_nonzero()) == 36


def test_no_aux_or_negative_pool_and_tied_max():
    from sentinel.p17.loss import labels, objective

    batch = [sample(16384, 26624, 36864, 47104)]
    x = torch.zeros(1, 17, requires_grad=True)
    loss, log = objective(x, None, labels(batch))
    assert log["skipped"] == 1 and torch.isfinite(loss)
    loss.backward()
    assert int(x.grad.count_nonzero()) == 4
