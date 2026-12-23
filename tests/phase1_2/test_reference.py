from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pytest
import torch
import yaml
from sentinel.p11.synthetic import fixtures
from sentinel.p12.audit import audit, bound
from sentinel.p12.stream import Decoder, TICK, listen, match, score
from sentinel.p12.network import CNN, Cache, Front, simulate
from sentinel.p12.profile import parity, timing
from sentinel.p12.experiment import continuous, sweep
from sentinel.p12.fit import fit
from sentinel.p12.scenes import check_segments, scenes, pcm16
from scripts.run_phase1_2 import save, lock_info


def toy():
    return fixtures(yaml.safe_load(Path("configs/phase1_1.yaml").read_text()))


def test_replay(tmp_path):
    audit(tmp_path)
    result = json.loads((tmp_path / "audit.json").read_text())
    assert result["totals"] == dict(
        pair=[120, 29], single=[436, 271], strict=[65, 6], prob=[1157, 6456]
    )
    assert result["bounds"] == [1487, 912, 1340, 910]


def test_historical_hash():
    import hashlib

    files = [
        line.split("  ", 1)[1]
        for line in Path("results/phase1_2/base.sha256").read_text().splitlines()
    ]
    manifest = "".join(
        f"{hashlib.sha256(Path(f).read_bytes()).hexdigest()}  {f}\n" for f in files
    )
    assert (
        hashlib.sha256(manifest.encode()).hexdigest()
        == "e0aad57107a3d64edc537fc7f6fb877f3480c4f6bac73728b75349d99e943fb5"
    )


def test_exhaustive_small():
    rng = np.random.default_rng(444)
    for _ in range(80):
        ends = sorted(rng.choice(30, 4, replace=False) * 1000)
        ticks = sorted(rng.choice(40, 6, replace=False) * 1000)
        for pair in (False, True):
            eligible = [
                t
                for i, t in enumerate(ticks)
                if not pair or (i and t - ticks[i - 1] <= 6144)
            ]
            for gap in (0, 6000):
                brute = max(
                    (n, -sum(b - a for a, b in zip(es, ts)))
                    for n in range(5)
                    for es in combinations(ends, n)
                    for ts in combinations(eligible, n)
                    if all(0 <= b - a <= 8192 for a, b in zip(es, ts))
                    and all(d >= gap for d in np.diff(ts))
                )
                assert bound(ends, ticks, gap, pair, 0, 8192) == brute[0]
                if not pair and not gap:
                    hits = match(ends, ticks)
                    assert (
                        len(hits),
                        -sum(ticks[j] - ends[i] for i, j in hits.items()),
                    ) == brute
    assert match([0, 0], [8192]) == {0: 0}
    assert match([10], [9, 8203]) == {}


def test_units():
    x = torch.tensor([[1.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    torch.testing.assert_close(score(x).sigmoid(), x.softmax(-1)[:, 0])
    assert score(x)[0] < 1


def decode(values):
    d = Decoder(4, 2, -1)
    for i, z in enumerate(values):
        d.step(i * TICK, z)
    return d


def test_release_and_gap():
    assert decode([2, -2, 2]).wakes == [4096]
    assert decode([2, -2, 0]).wakes == []
    assert decode([2, -2, -2, 2]).wakes == []
    assert decode([4, -2, 4]).wakes == [0, 4096]
    assert decode([4] * 20).wakes == [0]
    assert decode([4] * 21).stats["timeout"] == 1
    d = decode([2])
    d.step(2 * TICK, 2)
    assert d.stats["missing"] == 1 and not d.wakes
    d.sleep()
    d.step(4 * TICK, 2)
    assert not d.wakes
    with pytest.raises(ValueError):
        d.step(4 * TICK, 3)


@pytest.mark.parametrize(
    "n,h,length", [(512, 256, 63), (256, 256, 64), (256, 128, 127)]
)
def test_frontend(n, h, length):
    f = Front(n, h)
    torch.testing.assert_close(f.bank.sum(1), torch.ones(32))
    for scale in (0.0, 1e-20, 0.1):
        x = f(torch.randn(16384) * scale)
        assert x.shape == (length, 32) and torch.isfinite(x).all()
    net = CNN(length).eval()
    assert net(torch.randn(1, 1, length, 32)).shape == (1, 3)


def test_parity():
    torch.manual_seed(9)
    net = CNN().eval()
    assert sum(p.numel() for p in net.parameters()) == 16123
    assert sum(net.costs()) == 39168
    x = torch.randn(1, 1, 143, 32)
    q, _ = simulate(net, x)
    with torch.inference_mode():
        torch.testing.assert_close(net(x), net.folded()(x))
        for kind, cold, warm in [
            ("valid", 1016352, 313632),
            ("padded", 2467872, 313632),
            ("selective", 526368, 97440),
        ]:
            stats = parity(net, x, kind, 101)
            assert (stats["cold"][1], stats["warm"][1]) == (cold, warm)
        parity(q, x, "selective", 0)
        c = Cache(net)
        c.update(x[:, :, :63], 62)
        with pytest.raises(ValueError):
            c.update(x[:, :, 63:71], 78)


def test_chunks_idle_and_future():
    torch.manual_seed(81)
    model = CNN().eval()
    f = Front()
    raw = np.random.default_rng(73).normal(0, 0.1, 90127).astype("f")
    chunks = np.array_split(raw, 87)
    a, _ = listen(chunks, f, model, Decoder(4, 2), None)
    b, _ = listen([raw], f, model, Decoder(4, 2), None)
    assert a == b and a[0][0] == 16384 and a[-1][0] == len(raw) // 2048 * 2048
    y = continuous(chunks, f, model)
    np.testing.assert_allclose([(r[0], r[-2]) for r in a], y, atol=1e-4)
    raw[32000:] = 0
    c, _ = listen([raw], f, model, Decoder(4, 2), None)
    assert [r for r in a if r[0] <= 32000] == [r for r in c if r[0] <= 32000]
    quiet = np.zeros_like(raw)
    log, work = listen([quiet], f, model, Decoder(4, 2))
    assert not log and work["fft"] == work["mac"] == 0
    quiet[16000:17000] = 0.2
    quiet[65000:66000] = 0.2
    log, work = listen([quiet], f, model, Decoder(4, 2))
    assert sum(r[2] for r in log) == 2 and work["edges"] == 2
    assert log[0][0] == 16384
    quiet[16000:16200] = 0
    log, _ = listen([quiet], f, model, Decoder(4, 2))
    assert log[0][0] == 18432
    assert all(r[0] % 2048 == 0 for r in log)


def test_schedule():
    rows = timing(
        [(t, 1, t == 16384) for t in range(16384, 40960, 2048)], [2467872, 313632], 489
    )
    assert rows[0]["late"] and any("drop" in r for r in rows)
    assert all(r.get("depth", 0) <= 2 for r in rows)
    assert any(r.get("cold") for r in rows[1:])


def test_twins_and_noise():
    part = toy()["dev"]
    a, b, rows, _ = next(scenes(part, "dev", "10"))
    c, d, other, _ = next(scenes(part, "dev", "0"))
    assert np.allclose(a - b, c - d, atol=1e-6)
    assert [r["start"] for r in rows] == [r["start"] for r in other]
    assert pcm16(np.array([-2, 2])).tolist() == [-1, 32767 / 32768]
    for key, count in zip(["silence", "W0", "W1", "W2", "W3"], [0, 0, 6, 20, 37]):
        x, y, meta, _ = next(scenes(part, "dev", key, 1))
        assert len(meta) == count and np.array_equal(x, y)
        assert x.any() == (key != "silence")
    fixture = json.loads(Path("results/phase1_1/full/partitions.json").read_text())
    check_segments(fixture)
    fixture["cal"]["noise"]["running_tap"]["start"] = 0
    with pytest.raises(ValueError):
        check_segments(fixture)


def test_resume(tmp_path):
    cfg = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    cfg.update(epochs=2, updates=2, batch=30, mining=[1])

    def train(path, stop=None):
        path.mkdir(exist_ok=True)
        return fit(toy()["train"], cfg, path, "test", lambda *a: (1,), stop)

    train(tmp_path / "a", 1)
    a, _, h = train(tmp_path / "a")
    b, _, g = train(tmp_path / "b")
    assert g == h
    assert all(torch.equal(t, b.state_dict()[k]) for k, t in a.state_dict().items())


def test_lock(tmp_path):
    for name in ["model.pt", "curve.json", "choice.json", "history.json", "dev.json"]:
        (tmp_path / name).write_text("a")
    lock = lock_info(tmp_path, "id", {"seeds": [7319]})
    save(tmp_path / "lock", lock, True)
    with pytest.raises(FileExistsError):
        save(tmp_path / "lock", {}, True)
    (tmp_path / "model.pt").write_text("changed")
    assert lock != lock_info(tmp_path, "id", {"seeds": [7319]})
    with pytest.raises(ValueError):
        sweep({}, {}, "test")


def test_forced_and_expiry():
    d = decode([2])
    assert d.until == 2 * TICK
    d.step(TICK, -3, False)
    assert d.step(2 * TICK, 2, False)
    assert d.stats["forced"] == 2 and d.until == -1
    d.sleep()
    assert not d.step(3 * TICK, 4)
    assert not d.step(4 * TICK, 4)
    d.step(5 * TICK, -2)
    assert d.step(6 * TICK, 4)
    d = decode([2])
    d.step(TICK, -2, False)
    d.step(2 * TICK, -2, False)
    assert d.until == 2 * TICK and not d.wakes


def test_dense_decisions_and_restarts():
    torch.manual_seed(991)
    net = CNN().eval()
    f = Front()
    x = np.random.default_rng(33).normal(0, 0.2, 72000).astype("f")
    x += 0.5 * np.sin(2 * np.pi * 440 * np.arange(len(x)) / 16000)
    x[22000:51000] = 0
    with torch.no_grad():
        for b in net.blocks:
            for m in b.modules():
                if isinstance(m, torch.nn.Conv2d):
                    m.weight.mul_(1.6)
    ref = continuous([x], f, net)
    high = float(np.median([z for t, z in ref]))

    def run(kind):
        return listen(
            [x], f, net, Decoder(high, None, high - 0.000001), gate=(8, 4), kind=kind
        )[0]

    for kind in ("padded", "valid", "selective"):
        rows = run(kind)
        assert sum(r[2] for r in rows) == 2
        assert [r[0] for r in rows if r[-1]] == [r[0] for r in run("valid") if r[-1]]
        np.testing.assert_allclose(
            [r[-2] for r in rows], [dict(ref)[r[0]] for r in rows], atol=1e-4
        )


def test_oracle_policy_blocks_final_data():
    cfg = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    streams = {
        key: dict(scores=[(16384, 5.0), (18432, -5.0)], ends=[16384], hours=1)
        for key in cfg["conditions"]
    }
    streams.update(
        {
            key: dict(scores=[(16384, 3.0)], ends=[], hours=0.5)
            for key in cfg["profiles"]
        }
    )
    best, curve = sweep(streams, cfg, "cal")
    assert best["rank"][:3] == (True, 1.0, 1.0) and best["policy"]["high"] == 4
    assert any(not v["rank"][0] for v in curve)


def test_stationary_noise_and_continuous_tone():
    net = CNN().eval()
    f = Front()
    noise = np.random.default_rng(13).normal(0, 0.015, 64000).astype("f")
    tone = (0.04 * np.sin(2 * np.pi * 440 * np.arange(64000) / 16000)).astype("f")
    _, bed = listen([noise], f, net, Decoder(10))
    _, word = listen([tone], f, net, Decoder(10))
    assert bed["floor_updates"] > 0 and bed["idle"] > 100
    assert word["idle"] == 1 and word["edges"] == 1


def test_noise_before_first_complete_tick():
    x = np.random.default_rng(33).normal(0, 0.2, 22000).astype("f")
    rows, stats = listen([x], Front(), CNN().eval(), Decoder(3), gate=(8, 4))
    assert stats["edges"] == 1 and stats["floor_updates"] and not rows


def test_saved_smoke():
    from sentinel.download import digest

    path = Path("results/phase1_2/smoke")
    lock = json.loads((path / "lock.json").read_text())
    for name, h in lock["sha256"].items():
        assert digest(path / name) == h
    record = json.loads((path / "confirmed.json").read_text())
    assert record["source"] == "synthetic only" and record["lock"] == digest(
        path / "lock.json"
    )
    state = torch.load(path / "model.pt", weights_only=True)
    assert state["key"] == lock["key"]
    CNN().load_state_dict(state["net"])
    Front().load_state_dict(state["front"])
