import numpy as np
import pytest

from sentinel.p14.model import Front
from sentinel.p17.decode import Decoder
from sentinel.p17.model import Wake

from .test_scenes import Synthetic


def test_real_scores_both_clocks_and_parity():
    from sentinel.p17.scenes import Draw
    from sentinel.p17.verify import parity

    x = Draw(Synthetic(), 7319).batch()[0].pcm
    stats = parity(Wake().eval(), Front(), x)
    assert stats["ticks"] > 0 and stats["max_error"] <= 1e-4
    assert stats["fft"] == stats["cold"] * 48 + 8 * stats["ticks"]


def test_accelerated_matches_reference_including_timeouts():
    from sentinel.p17.evaluate import emit

    rng = np.random.default_rng(7319)
    for threshold in (0.0, 1.0, -1.0):
        z = rng.integers(-1, 2, 1000).astype("f")
        active = rng.random(1000) < 0.7
        d = Decoder(threshold)
        for i, v in enumerate(z):
            d.observe(i, v if active[i] else None)
        assert emit(z, active, threshold).tolist() == d.wakes


def test_cohorts_or_and_reject_missing_source():
    from sentinel.p17.evaluate import cut_counts

    meta = [(i, c, i != 0) for i in range(103) for c in ("silence", "noise", "speech")]
    peaks = np.zeros(309)
    peaks[[0, 1, 2, 5]] = 1
    assert cut_counts(meta, peaks, 1) == [1, 2, 0, 1]
    with pytest.raises(ValueError):
        cut_counts(meta[3:], peaks[3:], 1)


def test_gates_single_cutoff_and_earliest_epoch():
    from sentinel.p17.evaluate import candidate, select

    modes = [
        {"hits": [98, 99, 100], "fa": [0] * 5, "extra": 1, "cuts": [1] * 4}
        for _ in range(2)
    ]
    winners = [candidate(modes, epoch, 1.0) for epoch in [60, 40, 20]]
    assert select(winners)["epoch"] == 20
    for key, bad in [
        ("hits", [98, 99, 98]),
        ("hits", [97, 99, 100]),
        ("fa", [0, 2, 0, 0, 0]),
        ("cuts", [0, 0, 2, 0]),
    ]:
        point = candidate([modes[0], dict(modes[1], **{key: bad})], 20, 1.0)
        assert not point["pass"]
        assert select([point])["status"] == "failed"


def test_coverage_serializes_and_full_grid_reject_all():
    import json

    from sentinel.p17.evaluate import NEG, PRIMARY, grid
    from sentinel.p17.verify import coverage

    json.dumps(coverage(Synthetic(), 1), allow_nan=False)
    mask = np.ones(4, bool)
    streams = {
        k: {
            "z": np.array([-2.0, 0.0, 2.0, 3.0]),
            "schedules": [(mask,), (mask,)],
            "ends": [16384] if k in PRIMARY else [],
        }
        for k in PRIMARY + NEG
    }
    meta = [
        {"path": i, "context": c, "kind": "cut", "meta": {"remaining": int(i != 0)}}
        for i in range(103)
        for c in ("speech", "silence", "noise")
    ]
    curve = grid(streams, (np.zeros((309, 3)), np.ones((309, 3), bool), meta), 20)
    assert len(curve) == 226 and curve[-1]["cutoff"] is None
    assert curve[-1]["modes"][0]["fa"] == [0] * 5
    assert curve[96]["modes"][0]["cuts"] == [103, 103, 102, 102]
    assert curve[97]["modes"][1]["cuts"] == [0] * 4


def test_service_resets_when_gate_sleeps_between_ticks():
    from sentinel.p17.budget import estimate
    from sentinel.p17.evaluate import details, schedule

    live = np.ones(96, bool)
    live[66] = False
    live[79] = False
    sched = schedule(live, True, estimate(Wake()))
    assert sched[2]["cold"] == 3 and sched[2]["ticks"] == 4
    report = details(
        {
            "z": np.array([2.0, 0.0, 5.0, 3.0, 1.0]),
            "ends": [16384, 22528],
            "schedules": [sched],
            "rows": [],
        },
        0,
        1.0,
    )
    assert report["raw"]["hits"] == report["timed"]["hits"] == 2
    assert report["interrupts"] == [18385, 24529]
