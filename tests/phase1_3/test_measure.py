import numpy as np
import pytest
from sentinel.p13.data import pcm, component, scene, CFG
from sentinel.p13.score import decode, match, sweep
from sentinel.p13.draw import Sampler
from sentinel.p12.stream import Decoder
from sentinel.p11.synthetic import fixtures
import yaml
from pathlib import Path


def test_pcm():
    assert pcm(np.array([-3, -1, 0, 1, 2])).tolist() == [
        -32768,
        -32768,
        0,
        32767,
        32767,
    ]


def test_gain():
    for s in [20, 10, 0, -5]:
        x = np.sin(np.arange(16000) * 0.1)
        b = x * 0.05
        y, _, _, ok = component(x, b, s, 1)
        assert ok and 20 * np.log10(
            np.linalg.norm(y) / np.linalg.norm(b)
        ) == pytest.approx(s)
    assert not component(x, np.zeros_like(x), 10, 1)[-1]


def test_sweep():
    rng = np.random.default_rng(1)
    for m in [None, 2]:
        p = dict(high=4, medium=m, low=-2, refractory=2)
        z = rng.normal(-4, 3, 4000)
        assert decode(z, p).wakes == decode(z, p, fast=True).wakes
        d = Decoder(**p)
        for j, part in enumerate(np.array_split(z, 20)):
            for i, v in enumerate(part):
                d.step(16384 + 2048 * (j * 200 + i), v)
        assert d.wakes == decode(z, p).wakes
    streams = {
        k: dict(z=[-10, 3, 1, 3, -5], ends=[16384], hours=1)
        for k in CFG["conditions"] + CFG["profiles"]
    }
    for k in CFG["profiles"]:
        streams[k]["z"] = [-10] * 5
    chosen, rows = sweep(streams, "dev")
    assert chosen["hits"] == [1] * 3 and any(r["policy"]["high"] == 1e9 for r in rows)
    assert any(r["policy"]["high"] == 1.05 for r in rows)
    with pytest.raises(ValueError):
        sweep(streams, "test")


def test_match():
    assert match([100, 250], [101, 251]) == {0: 0, 1: 1}
    assert match([0], [8192]) == {0: 0}
    assert match([1], [0]) == {}
    assert match([1, 2], [3]) == {1: 0}
    assert decode([3, 0, 3, 5, -6, 5], dict(high=4, medium=2)).wakes == [20480, 26624]
    assert not decode([-10] * 50, dict(high=0)).wakes
