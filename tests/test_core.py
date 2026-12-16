from pathlib import Path
import io
import tarfile
import wave

import numpy as np
import pandas as pd
import pytest
import torch

from sentinel.activity import Collector, Detector, Ring
from sentinel.config import settings
from sentinel.data import mix, pcm, rms, shift, verify
from sentinel.download import extract
from sentinel.dsp import Bank, Noise, ranking
from sentinel.engine import Cache, Engine, Interrupts, Policy, Work, simulate
from sentinel.learn import Model, masked, mlp

CFG = settings()
A = CFG["audio"]
RNG = np.random.default_rng(42)


def dummy() -> Model:
    return Model(np.zeros((16, 8)), np.ones((16, 8)), np.arange(16),
                 np.zeros((16, 144)), np.zeros(16), np.zeros((3, 16)), np.zeros(3))


def test_speaker_split():
    df = pd.DataFrame(dict(split=["train", "validation", "test"], speaker=list("abc"), path=list("xyz")))
    verify(df)
    df.loc[1, "speaker"] = "a"
    with pytest.raises(ValueError, match="leakage"):
        verify(df)


def test_official_manifest():
    table = Path("data/manifests/speech.csv")
    if not table.exists():
        pytest.skip("Generate official manifest with runner for this integration check")
    df = pd.read_csv(table)
    verify(df)
    assert len(df) == 105829
    for s, name in (("test", "testing"), ("validation", "validation")):
        assert set(df[df.split == s].path) == set(Path(f"data/v2/{name}_list.txt").read_text().splitlines())


def test_safe_extraction(tmp_path):
    path = tmp_path / "bad.tar.gz"
    with tarfile.open(path, "w:gz") as t:
        t.addfile(tarfile.TarInfo("../outside.wav"), io.BytesIO())
    with pytest.raises(ValueError, match="Unsafe"):
        extract(path, tmp_path / "v2")
    assert not (tmp_path / "outside.wav").exists()


def test_preprocessing(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(np.array([-16384, 8192, 0], "<i2").tobytes())
    np.testing.assert_array_equal(pcm(path, 16000), [-0.5, 0.25, 0.])
    with pytest.raises(ValueError):
        pcm(path, 8000)
    assert shift(np.arange(5), -2).tolist() == [2, 3, 4, 0, 0]
    assert shift(np.arange(5), 2).tolist() == [0, 0, 0, 1, 2]


@pytest.mark.parametrize("db", [20, 10, 0, -5])
def test_snr(db):
    x, n = RNG.normal(size=(2, 16000))
    assert 20*np.log10(rms(x)/rms(mix(x, n, db)-x)) == pytest.approx(db, abs=1e-6)


def test_reference_and_fast_fft():
    bank = Bank(A)
    t = np.arange(256)/16000
    x = np.sin(2*np.pi*500*t)
    for y in (x, 0*x, x+0.2*np.cos(2*np.pi*2500*t), RNG.normal(size=256)):
        expected = abs(np.fft.rfft(y*bank.window)[np.array(A["bins"])//(16000//256)])**2
        np.testing.assert_allclose([bank.reference(y, i) for i in range(16)], expected, atol=1e-12)
        np.testing.assert_allclose(bank.powers(y)[0], expected, atol=1e-12)
    assert bank.powers(x)[0, 3] == pytest.approx(0.25, abs=1e-5)


def test_ranking_freshness_and_ema():
    bank = Bank(A)
    cfg = dict(CFG["noise"], period=1, stale=18)
    n = Noise(bank, cfg)
    np.testing.assert_array_equal(ranking(np.ones(16), n.snapshot(0), cfg), np.arange(16))
    frame = np.sin(2*np.pi*125*np.arange(256)/16000)
    n.refresh(frame, 0)
    prev = n.power[0]
    for k in range(1, 17):
        n.refresh(frame*0., k)
    assert n.power[0] == pytest.approx((1-cfg["beta"])*prev)
    assert ranking(np.ones(16), n.snapshot(16), cfg)[-1] == 0
    assert not n.snapshot(40).any()
    n.refresh(frame, 41, reset=True)
    assert (n.last >= 0).sum() == 1


def test_ring():
    r = Ring(5)
    r.write(np.arange(1, 4))
    assert r.read().tolist() == [0, 0, 1, 2, 3]
    r.write(np.arange(4, 8))
    assert r.read().tolist() == [3, 4, 5, 6, 7]
    r.write(np.arange(8))
    assert r.read().tolist() == [3, 4, 5, 6, 7]
    r.reset()
    assert not r.read().any()


@pytest.mark.parametrize("edge", [1, 12])
def test_candidate(edge):
    capture = Collector(A)
    x = np.arange((edge+60)*256)
    for i, frame in enumerate(x.reshape(-1, 256), 1):
        candidate = capture.push(frame, i == edge)
        if i < edge+60:
            assert candidate is None
    assert candidate.trigger == edge*256 and candidate.end == len(x)
    np.testing.assert_array_equal(candidate.audio, np.pad(x, (1024, 0))[-16384:])


def test_activity_release_and_freeze():
    d = Detector(CFG["detector"])
    for _ in range(24):
        assert not d.step(0.01)[0]
    assert not d.step(.1)[0]
    assert d.step(.1)[0]
    for _ in range(40):
        d.step(.2)
    assert d.floor == pytest.approx(0.01)
    for _ in range(6):
        d.step(0.01)
    assert not d.active
    d.step(.02)
    assert d.floor == pytest.approx(.01+.01/16)


def test_persistent_noise():
    d = Detector(CFG["detector"])
    for _ in range(24):
        d.step(.001)
    for _ in range(140):
        d.step(.04)
    assert d.recoveries == 1 and d.floor == pytest.approx(.04, abs=.001)


def test_mask_identity():
    z = np.arange(128).reshape(16, 8)
    valid = np.arange(16) == 7
    x = masked(z, valid)
    assert x.shape == (144,) and x[135] == 1 and x[56] == 56
    assert np.count_nonzero(x) == 9


def test_only_new_columns(monkeypatch):
    bank, work = Bank(A), Work()
    seen, original = [], bank.powers

    def spy(audio, ids):
        seen.extend(ids)
        return original(audio, ids)

    monkeypatch.setattr(bank, "powers", spy)
    cache = Cache(bank, dummy(), np.zeros(16384), work)
    cache.compute(np.array([7, 3]))
    cache.compute(np.array([3, 9]))
    cache.compute(np.array([7, 3]))
    assert seen == [7, 3, 9] and work.bin_frames == 3*64


@pytest.mark.parametrize("logits,stages,decision", [
    ([0, 0, 0], 3, False), ([8, 0, 0], 1, True), ([0, 8, 0], 1, False)])
def test_escalation(logits, stages, decision):
    m = dummy()
    m.b2[:] = logits
    e = Engine("D", Bank(A), m, CFG, Policy(.6, .5, .05))
    e.begin(np.zeros(16))
    assert e.infer(np.zeros(16384)) == decision
    assert e.work.classifications == stages
    assert e.work.candidate_bins == (4 if stages == 1 else 16)


def test_numpy_pytorch():
    torch.manual_seed(27)
    net = mlp(144, 16)
    x = RNG.normal(size=(100, 144)).astype("f")
    m = Model(None, None, None, *(p.detach().numpy() for p in net.parameters()))
    np.testing.assert_allclose(m.logits(x), net(torch.from_numpy(x)).detach().numpy(), atol=1e-6)
    assert m.macs == 2352 and sum(p.numel() for p in net.parameters()) == 2371


def test_cooldown():
    irq = Interrupts(100)
    for t in (2, 42, 101, 102):
        irq.emit(t)
    assert irq.wakes == [2, 102] and irq.suppressed == 2


def test_causality_and_baseline_cost():
    x = np.zeros((128, 256), dtype="f")
    x[32:48] = .1
    policies = {n: Policy(.1, .9, 0.) for n in "ABCD"}
    before, _ = simulate([x[:94]], CFG, dummy(), policies)
    x[94:] = 0.9
    after, state = simulate([x], CFG, dummy(), policies)
    for name in policies:
        assert before[name]["wakes"] == [w for w in after[name]["wakes"] if w <= 94*256]
    assert before["B"]["wakes"] == [94*256]
    assert state["accepted"][0] == 34*256
    assert after["A"]["work"]["recurrences"] == 128*16*256
    assert after["A"]["work"]["classifications"] == 5
    for n in "BC":
        assert after[n]["work"]["recurrences"] == 64*16*256
    w = after["D"]["work"]
    assert w["recurrences"] == (64*16+w["refreshes"])*256 and w["refreshes"] > 0


def test_prefix_order_and_second_stage_exit():
    m = dummy()
    # A GO logit changes only when the eighth-ranked bin is revealed.
    m.w1[0, 128+8] = 1.
    m.w2[0, 0] = 10.
    e = Engine("C", Bank(A), m, CFG, Policy(.6, .5, .05))
    assert e.infer(np.zeros(16384))
    assert e.work.classifications == 2 and e.work.candidate_bins == 8
    assert np.flatnonzero(e.chosen).tolist() == list(range(8, 16))


def test_stream_partition_invariance():
    frames = RNG.standard_normal((300, 256), dtype=np.float32)*1e-4
    frames[55:80] += .2
    policies = {n:Policy(.25, .7, .03) for n in "ABCD"}
    batched, _ = simulate([frames], CFG, dummy(), policies, collect=True)
    single, _ = simulate(iter(frames), CFG, dummy(), policies, collect=True)
    assert batched == single


def test_wav_frame_reader(tmp_path):
    from sentinel.engine import wav_frames
    path = tmp_path / "stream.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(np.arange(525, dtype="<i2").tobytes())
    frames = list(wav_frames(path, CFG))
    assert len(frames) == 2
    np.testing.assert_array_equal(np.concatenate(frames)*32768., np.arange(512))
