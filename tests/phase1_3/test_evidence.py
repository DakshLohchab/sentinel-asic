"""Offline integrity assertions on the real Phase 1.3 campaign."""

import gzip
import json
import pytest
from sentinel.p13.data import OUT, CFG
from sentinel.p13.score import decode, match


def read(p):
    return json.loads(p.read_text())


def test_raw_measurement():
    history = read(OUT / "reference_history.json")
    assert len(history) == CFG["epochs"]
    assert history[-1]["unique"] == 84843
    for kind in ("speech", "background", "partial"):
        assert history[-1]["levels"][kind + "_post_samples"] == 0
    gates = read(OUT / "gate.json")
    for name, ticks, cold in [
        ("G0", 281243, 1),
        ("G3", 135929, 8764),
        ("G4", 80867, 5063),
    ]:
        assert (gates["W0"][name]["ticks"], gates["W0"][name]["cold"]) == (ticks, cold)
    for name in ["G4", "G4b", "G4b_fixed"]:
        for k in ["white", "pink", "tap", "tone", "W0"]:
            v = gates[k][name]
            assert v["frames"] == 2250000
            assert v["active"] / v["frames"] == v["duty"]
            assert v["duty"] <= CFG["mixed" if k == "W0" else "stationary"]
            assert v["fft"] == 55 * v["cold"] + 8 * v["ticks"]


@pytest.mark.parametrize("name", ["reference", "corrected"])
@pytest.mark.parametrize("word", CFG["words"])
def test_emission_replay(name, word):
    p = OUT / (name + "_" + word)
    events = read(p / "events.json")
    point = read(p / "choice.json")
    curve = json.loads(gzip.decompress((p / "curve.json.gz").read_bytes()))
    assert point == max(curve, key=lambda r: r["rank"])
    for k, v in events.items():
        rows = json.loads(gzip.decompress((p / (k + ".json.gz")).read_bytes()))
        r = v["continuous"]
        ends = [e["end"] for e in rows["placements"] if e["target"]]
        assert all(
            e["path"].startswith(word + "/") == e["target"] for e in rows["placements"]
        )
        if k in CFG["profiles"]:
            assert not ends and r["hours"] == 1
        if k in CFG["conditions"][1:]:
            assert all(
                e["zero"] or abs(e["snr"] - int(k)) <= 0.25 for e in rows["placements"]
            )
        assert decode(rows["scores"], point["policy"]).wakes == r["wakes"]
        assert sorted(match(ends, r["wakes"])) == r["ids"]
        for gate in ["G0", "G3", "G4", "G4b", "G4b_fixed"]:
            g = v[gate]
            assert sorted(set(r["ids"]) - set(g["ids"])) == g["lost"]
            assert sorted(set(g["ids"]) - set(r["ids"])) == g["gained"]
    assert any(
        e["path"].startswith(("go" if word == "marvin" else "marvin") + "/")
        for e in json.loads(gzip.decompress((p / "W3.json.gz").read_bytes()))[
            "placements"
        ]
    )


def test_sensitivity_and_mixed_work():
    diagnostic = read(OUT / "sensitivity.json")
    for model in ("reference", "corrected"):
        mixed = read(OUT / (model + "_mixed.json"))
        for word in CFG["words"]:
            r = diagnostic[model + "_" + word]
            assert {t["policy"].get("refractory", 2) for t in r["old_grid"]} == {
                2,
                3,
                10,
            }
            assert all(d["post_outside"] == 0 for d in r["detail"].values())
            for gate in ("G4", "G4b", "G4b_fixed"):
                expected = read(OUT / "gate.json")["W0"][gate]
                observed = mixed[gate][word]["work"]
                assert observed["forced_frames"] == 0
                for field in ("ticks", "cold", "fft", "duty"):
                    assert observed[field] == expected[field]


@pytest.mark.parametrize("word", CFG["words"])
def test_interrupts(word):
    records = read(OUT / ("interrupts_" + word + ".json"))
    for model in ("reference", "corrected"):
        ideal = read(OUT / (model + "_" + word) / "events.json")
        for c, arms in records[model].items():
            for gate, estimates in arms.items():
                for r in estimates.values():
                    assert r["drops"] == 0 and r["max"] >= r["p95"]
                    assert all(
                        t > e
                        for t, e in zip(
                            r["interrupts"], ideal[c][gate]["wakes"], strict=True
                        )
                    )
                    if ideal[c][gate]["work"]["cold"]:
                        assert r["late"] > 0
