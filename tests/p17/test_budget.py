import torch

from sentinel.p17.model import Cache, Wake


def test_actual_sparse_macs_include_wake_exclude_aux():
    from sentinel.p17.budget import estimate

    m = Wake().eval()
    work = estimate(m)
    assert work["deployed"] == 31533 and work["training"] == 35025
    assert work["storage"]["pcm"] == 32768
    assert work["storage"]["parameters"] >= 126132
    assert (
        work["area_three_mm2"] == 2.819744784
        or abs(work["area_three_mm2"] - 2.82) < 0.002
    )
    assert work["dense_aux_macs"] == 17 * 96 * 36
    totals = []

    def mac(layer, inputs, y):
        totals.append(layer.weight.numel() * y.numel() // layer.weight.shape[0])

    for module in m.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            module.register_forward_hook(mac)
    cache = Cache(m)
    for name, t, n, expected in [("cold", 55, 56, 349792), ("warm", 63, 8, 83712)]:
        totals.clear()
        cache.step(torch.zeros(1, 1, n, 32), t)
        assert sum(totals) == work[name]["mac"] == expected
        assert work[name]["cycles"] <= 1280000
    totals.clear()
    m(torch.zeros(1, 1, 184, 32), auxiliary=True)
    assert sum(totals) == work["dense_train_macs"]


def test_deadline_and_output_delays():
    from sentinel.p17.budget import estimate, service

    w = estimate(Wake())
    ticks = list(range(28118))
    r = service(ticks, [True] * len(ticks), w)
    assert r["drops"] == r["late"] == r["backlog"] == 0
    r = service([0, 1, 4], [True, False, True], w)
    assert (
        r["interrupts"][0] > 16384
        and r["interrupts"][1] - 18432 < r["interrupts"][0] - 16384
    )
    w["cold"]["cycles"] = 3000000
    r = service(ticks[:12], [True] * 12, w)
    assert r["drops"] > 0 and r["late"] > 0
