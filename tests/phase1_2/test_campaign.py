from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
import pytest
import yaml

from sentinel.p12.controls import factory
from sentinel.p12.diagnostics import verdict, listener_cost, causes
from sentinel.p12.experiment import continuous
from sentinel.p12.stream import score, Decoder


@pytest.mark.parametrize(
    "name", ["r4_band", "r4_cell", "cnn_native", "cnn_256", "cnn_128", "cnn_base"]
)
def test_control_batched_clock(name):
    torch.manual_seed(301)
    model, front = factory(name)
    model.eval()
    audio = torch.randn(269003)
    front.fit(torch.randn(16, 16384))
    windows = audio.unfold(0, 16384, 2048)
    with torch.no_grad():
        z = score(model(front(windows)[:, None]))
    actual = continuous(np.array_split(audio.numpy(), 3), front, model)
    assert [t for t, _ in actual] == list(range(16384, len(audio) + 1, 2048))
    np.testing.assert_allclose([v for _, v in actual], z.numpy(), atol=1e-4)


def test_actual_interrupt_may_miss():
    rows = [(16384, 3), (18432, 0), (20480, 0)]
    # Ideal hit exactly on the deadline. A cold start cannot satisfy it.
    stats = listener_cost(rows, [16384], [16384], [8192])
    assert stats["serialized"]["hits"] == 0
    assert stats["serialized"]["late"] == 1
    assert stats["fft"] == 79
    assert stats["mac"] == 526368 + 2 * 97440
    assert stats["serialized"]["interrupts"][0] > 16384
    assert listener_cost([], [], [], [])["mac"] == 0
    with pytest.raises(ValueError):
        listener_cost(rows, [16384], [], [], dict(mac=0))


def test_waterfall_disarmed_vs_low():
    d = Decoder(3, 1)
    rows = [(16384, 4), (18432, 4), (20480, -5), (22528, -5), (24576, -5)]
    for t, z in rows:
        d.step(t, z)
    assert d.suppressed == {18432}
    items = [
        dict(path="go", overlap=False, censored=False, snr_db=None, end=t)
        for t in (0, 16384, 18432, 20480, 32768)
    ]
    assert causes(items, rows, d.wakes, {1: 0}, dict(high=3, medium=1), d.suppressed)[
        "counts"
    ] == dict(startup=1, hit=1, disarm=1, score=1, no_scheduled_view=1)


def test_contracts_independent():
    cfg = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    good = {k: dict(hits=98, total=100) for k in cfg["conditions"]}
    good.update(
        {k: dict(rate=1.0, exposure_h=10.0, upper95=1.7) for k in cfg["profiles"]}
    )
    good["-5"]["hits"] = 0
    trial = dict(gated=deepcopy(good), continuous=deepcopy(good))
    assert not verdict(trial, cfg, True)["quality_for_gate_savings"]
    report = verdict(trial, cfg, False)
    assert report["gated"] == dict(
        original="INCOMPLETE", proposed="PASS", negative_upper_bound_met=False
    )
    assert report["quality_for_gate_savings"]
    trial["gated"]["10"]["hits"] = 96
    assert not verdict(trial, cfg, False)["quality_for_gate_savings"]
    trial["continuous"]["W0"]["rate"] = 1.1
    assert verdict(trial, cfg, False)["continuous"]["proposed"] == "FAIL"
    trial["gated"]["W3"]["exposure_h"] = 9.99
    assert verdict(trial, cfg, False)["gated"]["proposed"] == "INCOMPLETE"


def test_archived_rehearsal():
    import gzip
    import json
    import hashlib

    root = Path("results/phase1_2/rehearsal")
    summary = json.loads((root / "campaign.json").read_text())
    assert summary["synthetic"] and summary["primary"] == 7319
    assert set(summary["seeds"]) == {"7319", "7320", "7321"}
    for seed, row in summary["seeds"].items():

        def load(name):
            return gzip.decompress((root / f"{seed}_{name}.gz").read_bytes())

        lock = json.loads(load("lock.json"))
        assert str(lock["seed"]) == seed
        for name, h in {
            **lock["sha256"],
            "confirmed.json": row["digest"],
            "lock.json": row["lock"],
        }.items():
            if name.endswith(".json"):
                assert hashlib.sha256(load(name)).hexdigest() == h
        run = json.loads(load("confirmed.json"))
        assert run["source"] == "synthetic only"
        assert run["lock"] == row["lock"]
        assert not run["verdict"]["quality_for_gate_savings"]
        for arm in ("continuous", "gated"):
            assert run["verdict"][arm]["proposed"] == "INCOMPLETE"
            for trial in run[arm].values():
                assert trial["cost"]["serialized"]["drops"] == 0
                if trial["total"]:
                    assert sum(trial["waterfall"]["counts"].values()) == trial["total"]
                    assert trial["waterfall"]["counts"].get("hit", 0) == trial["hits"]
