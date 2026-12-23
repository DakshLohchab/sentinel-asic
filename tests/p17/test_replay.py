import os

import numpy as np
import pytest

from sentinel.p14.core import match14
from sentinel.p14.stream import rollout


def test_veto_is_not_low_evidence():
    from sentinel.p17.decode import historical

    p = {"high": 4.75, "low": -1, "completion": 2.5}
    z = np.array([[5, 3], [6, 0], [5, 3]], float)
    assert historical(z, None, p) == [16384, 20480]
    assert historical(z, None, p, raw=True) == [16384]
    z[1, 0] = -2
    assert historical(z, None, p, raw=True) == [16384, 20480]
    assert historical(z, [True, False, True], p) == [16384]


def test_historical_votes_reserve_two_and_compare_original():
    from sentinel.p17.decode import historical

    p = {"high": 5, "medium": 1, "low": -1}
    assert historical([[1, 0], [0, 0], [1, 0]], [1, 0, 0], p) == [20480]
    rng = np.random.default_rng(7319)
    for _ in range(8):
        v = {
            "z": rng.integers(-5, 6, (125, 2)).astype("f"),
            "live": rng.random(1056) < 0.4,
        }
        for gated in [False, True]:
            for policy in [
                p,
                {"high": 3, "low": -1},
                {"high": 4, "medium": 2, "low": -1, "completion": 1},
            ]:
                mask = v["live"][63::8] if gated else None
                assert (
                    historical(v["z"], mask, policy)
                    == rollout(v, policy, gated)[0].wakes
                )


def test_bound_groups_distinct_sources_and_allows_early_vote():
    from sentinel.p17.replay import ceiling

    # Two equal source maxima cap high. Only a pair finishing in-window survives.
    z = np.array([[4.0, 3], [4.0, 3], [-9.0, 0]])
    lone = np.array([[4.0, 3], [-9.0, 0], [-9.0, 0]])
    negatives = [[(i, lone) for i in (0, 0, 1)]]
    assert ceiling([(z, [20480])], negatives) == [1]
    assert ceiling([(lone, [18432])], negatives) == [0]


@pytest.mark.skipif(not os.getenv("SENTINEL_SCORES"), reason="optional private replay")
def test_private_replay():
    from sentinel.p17.decode import historical
    from sentinel.p17.replay import NEG, PRIMARY, bounds, cohorts, load

    zs, meta, policies = load(os.environ["SENTINEL_SCORES"])
    assert bounds(zs, meta) == ([40, 41, 50], [65, 65, 64])
    assert len(policies) == 1830 and not any(p["dev_ok"] for p in policies)
    for high, n in [(4.75, 139), (3.75, 306)]:
        z = np.concatenate([zs[c + "_z"] for c in PRIMARY])
        assert len(z[z[:, 0] >= high]) == n
        assert np.all(z[z[:, 0] >= high, 1] >= 2.5)
    for p, hits, counts, w3 in [
        ({"high": 5, "low": -1, "medium": 1}, [76, 78, 78], [18, 30], 4),
        ({"high": 4.75, "low": -1}, [33, 34, 38], [1, 1], 0),
        ({"high": 4.75, "low": -1, "completion": 2.5}, [34, 36, 41], [1, 1], 0),
        ({"high": 3.75, "low": -1}, [55, 54, 52], [8, 6], 1),
        ({"high": 3.75, "low": -1, "completion": 2.5}, [59, 58, 57], [8, 6], 1),
    ]:
        for gated in (True, False):
            for c in PRIMARY + NEG:
                z, live = zs[c + "_z"], zs[c + "_live"]
                mask = live[63::8] if gated else None
                wakes = historical(z, mask, p)
                assert wakes == rollout({"z": z, "live": live}, p, gated)[0].wakes
                if "completion" in p:
                    assert historical(z, mask, p, raw=True) == historical(
                        z, mask, {"high": p["high"], "low": -1}
                    )
                if c in PRIMARY:
                    assert (
                        len(match14(meta[c]["ends"], wakes)) == hits[PRIMARY.index(c)]
                    )
                else:
                    expected = (
                        [0, 0, 1, 1 if gated else 2, 4] if w3 == 4 else [0, 0, 0, 0, w3]
                    )
                    assert len(wakes) == expected[NEG.index(c)]
                    if c == "W3" and w3 == 4:
                        assert [t / 16000 for t in wakes] == [
                            796.416,
                            1473.792,
                            1688.064,
                            3270.912,
                        ]
            assert cohorts(zs, meta, p, gated) == (counts, counts, 102)


@pytest.mark.skipif(
    not (os.getenv("SENTINEL_V2") and os.getenv("SENTINEL_SCORES")),
    reason="optional original audio and scores",
)
def test_original_pcm_masks_and_probe_metadata():
    from collections import Counter
    from pathlib import Path

    from sentinel.p13.data import encode, scene
    from sentinel.p14.fragments import cases
    from sentinel.p17.model import activity
    from sentinel.p17.replay import NEG, PRIMARY, load
    from sentinel.p17.scenes import partitions

    z, m, _ = load(os.environ["SENTINEL_SCORES"])
    dev = partitions(Path(os.environ["SENTINEL_V2"]), dev=True)["dev"]
    for k in PRIMARY + ("0", "-5") + NEG:
        ends = []

        def generate(condition=k, events=ends):
            for x, _, rows, stats in scene(
                dev, "marvin", "dev", condition, 60 if condition in NEG else None
            ):
                assert not stats["mix_post_samples"]
                events.extend(r["end"] for r in rows if r["target"])
                yield x

        assert np.array_equal(activity(generate()), z[k + "_live"])
        assert ends == m[k]["ends"]
    for i, ((p, c, u, x, g, meta), row) in enumerate(
        zip(cases(dev, "marvin"), m["probe_rows"], strict=True)
    ):
        assert (p, c, u) == (row["path"], row["context"], row["kind"])
        for key in ["end", "cut_samples", "remaining"]:
            assert meta.get(key) == row["meta"].get(key)
        assert np.array_equal(
            activity([encode(x, Counter(), c, g)]), z["probe_live"][i]
        )
