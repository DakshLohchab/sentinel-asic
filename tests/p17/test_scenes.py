import functools
import operator
import os

import numpy as np
import pytest

from sentinel.data import Split
from sentinel.p11.bench import bounds


class Synthetic(Split):
    def __init__(self):
        r = np.random.default_rng(18)
        super().__init__(
            None,
            16000,
            [
                [],
                [
                    f"{word}/{i}_nohash_0.wav"
                    for word in ("marvin", "go", "cat")
                    for i in range(30)
                ],
            ],
            {"white_noise": r.normal(0, 0.03, 85000).astype("f")},
        )

    def read(self, name, length):
        x = np.zeros(length, "f")
        n = int(name.split("/")[1].split("_")[0])
        x[2400:8800] = 0.3 * np.sin(np.arange(6400) * (0.06 + 0.01 * n))
        return x


def test_balanced_matched_pcm_and_context():
    from sentinel.p17.scenes import Draw

    d = Draw(Synthetic(), 7319)
    batch = d.batch()
    assert len(batch) == 64
    assert {s.scene for s in batch[:16]} == {
        "single",
        "pair",
        "interrupt",
        "late",
        "overlap",
        "transient",
        "fragment",
    }
    assert {s.context for s in batch[:16]} == {"speech", "silence", "noise"}
    assert len({s.ends[0] % 2048 for s in batch[:16]}) > 10
    assert sum(bool(s.ends) for s in batch) == 16
    assert sum(bool(s.competitors) for s in batch[32:56]) == 24
    for pos, neg in zip(batch[:16], batch[16:32], strict=True):
        assert (
            pos.pair == neg.pair and pos.targets == neg.targets and pos.gain == neg.gain
        )
        assert len(pos.ends) == (2 if pos.scene == "pair" else 1)
        assert all(16384 <= t <= 40960 for t in pos.ends)
        assert not neg.ends and len(neg.cuts) == len(pos.ends)
        assert all(
            1600 <= c["removed"] <= 4000 and c["remaining"] >= 1600 for c in neg.cuts
        )
        assert np.array_equal(pos.removed, neg.removed)
        assert np.array_equal(
            pos.pcm[pos.ends[-1] + 16000 :], neg.pcm[pos.ends[-1] + 16000 :]
        )
        assert np.any(pos.pcm != neg.pcm)
        if pos.context == "speech":
            assert pos.ends[-1] in [a for a, b, p in pos.competitors]
    for s in batch:
        assert s.pcm.shape == (49152,) and np.max(abs(s.pcm)) < 0.981
        assert np.array_equal(s.pcm * 32768, np.round(s.pcm * 32768))
        assert all(
            0 <= a < b <= 36864 and not p.startswith("marvin/")
            for a, b, p in s.competitors
        )
        assert all(abs(db - float(s.snr)) < 0.02 for db in s.measured)
    assert not any(s.targets or s.competitors for s in batch[56:])
    assert any(not np.any(s.pcm) for s in batch[56:])


def test_reject_suspect_cuts_and_censored_sources():
    from sentinel.p17.scenes import quality

    x = Synthetic().read("marvin/1_nohash_0.wav", 16000)
    a, b = bounds(x)
    assert not quality(x, a, b, 2000)
    assert "empty" in quality(x, a, b, 7000)
    x[b - 2000 : b] = 0
    assert "weak" in quality(x, a, b, 2000)
    x[4000] = 1
    assert "clipped" in quality(x, a, b, 2000)
    assert "censored" in quality(x, 0, b, 2000)


def test_earliest_latest_and_exact_restart():
    from sentinel.p17.scenes import Draw

    d = Draw(Synthetic(), 7319)
    for t in (16384, 40960):
        assert d.paired("single", "silence", t)[0].ends == (t,)
    state = d.state()
    a = d.batch()
    d.restore(state)
    b = d.batch()
    assert all(np.array_equal(x.pcm, y.pcm) for x, y in zip(a, b, strict=True))


@pytest.mark.skipif(not os.getenv("SENTINEL_V2"), reason="optional local V2")
def test_official_splits_and_all_historical_fragments():
    from pathlib import Path

    from sentinel.p14.fragments import audit_pairs
    from sentinel.p17.scenes import Draw, partitions

    parts = partitions(Path(os.environ["SENTINEL_V2"]), dev=True)
    assert set(parts) == {"train", "dev"}
    assert len(functools.reduce(operator.iadd, parts["train"].words, [])) == 84843
    assert set(parts["train"].noise) == {
        "white_noise",
        "exercise_bike",
        "dude_miaowing",
    }
    with pytest.raises(ValueError):
        Draw(parts["dev"], 7319)
    a = audit_pairs(parts["dev"], "marvin")
    assert (a["n"], a["empty_prefix"], a["no_energy"]) == (103, 1, 0)
    train = Draw(parts["train"], 7319)
    for _ in range(3):
        for s in train.batch():
            assert all(t <= 36864 for _, t, _ in s.competitors)


def test_overlap_really_overlaps_and_early_tails_match():
    from sentinel.p17.scenes import Draw

    d = Draw(Synthetic(), 40)
    for _ in range(10):
        a, b = d.paired("overlap", "silence", 40960)
        assert a.competitors[0][1] > a.ends[0] - 6400
        assert np.array_equal(a.pcm[: a.ends[0] - 16000], b.pcm[: a.ends[0] - 16000])


def test_reject_changed_waveform(tmp_path):
    from sentinel.p17.scenes import verify_audio

    (tmp_path / "a.wav").write_bytes(b"fake")
    with pytest.raises(ValueError):
        verify_audio({"train": Split(tmp_path, 16000, [["a.wav"], []], {})})


def test_short_late_targets_preserve_interferer_tail():
    from sentinel.p17.scenes import Draw

    class Short(Synthetic):
        def read(self, name, length):
            v = super().read(name, length)
            if name.startswith("marvin/"):
                v[5760:] = 0.0
            return v

    d = Draw(Short(), 42)
    for kind in ("interrupt", "fragment", "overlap"):
        s, _ = d.paired(kind, "noise", 40960)
        assert s.competitors[0][1] <= 36864


def test_actual_rendered_snr_includes_the_splice():
    from sentinel.p12.scenes import rms
    from sentinel.p17.scenes import Draw

    d = Draw(Synthetic(), 7319)
    full, cut = d.paired("single", "speech", 23552)
    assert full.snr == "10"
    region = slice(23552 - 6400, 23552)
    bed = full.removed[region]
    observed = 20 * np.log10(rms(full.pcm[region] - bed) / rms(bed))
    assert observed == pytest.approx(10, abs=0.002)
    assert np.array_equal(full.pcm[23552:], cut.pcm[23552:])


def test_short_first_competitor_preserves_tail(monkeypatch):
    """Positive jitter after a short word can push the second end past the ring budget."""
    from sentinel.p17.scenes import LAST_OTHER, Draw, N

    class Late:
        def integers(self, low, high):
            assert (low, high) in ((16384, LAST_OTHER + 1), (-2000, 1601))
            return high - 1

    draw = Draw(Synthetic(), 7319)
    draw.rng = Late()
    monkeypatch.setattr(draw, "condition", lambda: "10")
    monkeypatch.setattr(draw, "bed", lambda snr: (np.full(N, 0.01), None))
    durations = iter([800, 6400])

    def short(**kwargs):
        duration = next(durations)
        return "cat/x.wav", np.full(16000, 0.2), 0, duration, 0

    monkeypatch.setattr(draw, "source", short)
    s = draw.negative(1)
    assert s.competitors == (
        (LAST_OTHER - 800, LAST_OTHER, "cat/x.wav"),
        (LAST_OTHER - 6400, LAST_OTHER, "cat/x.wav"),
    )
    assert N - s.competitors[-1][1] == 12288


def test_snr_cancellation_leaves_headroom_for_isolated_pcm():
    from sentinel.p17.scenes import check_snr

    # The mix can be quiet even when a component would clip in isolation.
    noise = np.full(5120, 0.02)
    noise[10] = 1.45
    signal = np.ones_like(noise)
    signal[10] = -6.0
    signal *= np.linalg.norm(noise) * 10**0.5 / np.linalg.norm(signal)
    assert np.max(abs(noise + signal)) * 0.8 < 0.98
    gain, db = check_snr([(signal, noise)], "10", 0.8)
    assert gain == pytest.approx(0.98 / 1.45)
    assert db[0] == pytest.approx(10, abs=0.01)
    assert check_snr([(signal, noise)], "10", 0.4)[0] == 0.4
    with pytest.raises(ValueError, match="post-PCM"):
        check_snr([(noise * 0.5, noise)], "10", 0.8)
