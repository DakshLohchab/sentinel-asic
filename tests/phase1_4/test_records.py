import json, gzip
import numpy as np
import pytest
from sentinel.p14.core import OUT, CFG, OLD, match14
from sentinel.p14.stream import screen, rollout, search
from sentinel.p14.audit import split_causes
from sentinel.p14.train import atomic, restore, signature
from sentinel.p14.draw import Draw


def test_real_replay():
    for c, old, new in zip(["clean", "20", "10"], [61, 58, 60], [75, 72, 72]):
        data = json.loads(
            gzip.decompress((OUT / ("heads_" + c + ".json.gz")).read_bytes())
        )
        labels = json.loads(
            gzip.decompress((OLD / "corrected_marvin" / (c + ".json.gz")).read_bytes())
        )
        np.testing.assert_allclose(
            np.minimum(data["word"], data["completion"]),
            labels["scores"],
            rtol=0,
            atol=1e-4,
        )
        ends = [e["end"] for e in labels["placements"] if e["target"]]
        for key in ["continuous", "G4b_fixed"]:
            assert len(match14(ends, data[key]["wakes"], 0)) == old
            assert len(match14(ends, data[key]["wakes"])) == new
            assert len(data[key]["events"]) == 103


def test_interrupted_checkpoint(tmp_path):
    d = Draw()
    d.take("x", np.arange(8), 3)
    p = tmp_path / "checkpoint.pt"
    atomic(dict(sampler=d, source=signature()), p)
    restored = restore(p)["sampler"]
    assert np.array_equal(
        d.take("x", np.arange(8), 12), restored.take("x", np.arange(8), 12)
    )
    p.write_bytes(p.read_bytes()[:-13])
    with pytest.raises(ValueError):
        restore(p)


def test_fragment_protocol():
    old = json.loads((OUT / "legacy_cuts.json").read_text())["marvin"]["trials"]
    assert (
        old["legacy_cut"]["wakes"]
        == json.loads((OLD / "corrected_marvin/fragments.json").read_text())["wakes"]
    )
    assert all(len(set(t["paths"])) == 103 for t in old.values())
    assert set(old["noise_cut"]["paths"]) == set(old["speech_full"]["paths"])
    r = json.loads((OUT / "paired_inputs.json").read_text())
    assert r["marvin"]["n"] - r["marvin"]["empty_prefix"] >= 100
    assert all(x["no_energy"] == 0 and x["short"] == 0 for x in r.values())


def test_dual_decisions():
    v = dict(
        z=np.array([[4, -2], [2, 2], [3, 3], [5, 1]]),
        live=np.ones(88, bool),
        ends=[18432],
        hours=1,
    )
    p = {"high": 4, "medium": 2, "completion": 2}
    assert rollout(v, p, False)[0].wakes == [20480]
    assert rollout(v, dict(high=4), False)[0].wakes == [16384]
    v["live"][72:] = False
    d, w = rollout(v, p, True)
    assert d.wakes == [20480] and w["forced"] == 1
    with pytest.raises(ValueError):
        search({}, role="test")
    for a, b, expected in [
        ([0], [1], "word_miss"),
        ([1], [0], "completion_veto"),
        ([0], [0], "both_missed"),
    ]:
        assert split_causes([16384], a, b, 1, 1)[0]["cause"] == expected
