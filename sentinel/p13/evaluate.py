"""Reference inference and per-word causal event diagnostics."""

from collections import Counter
from pathlib import Path
import gzip, hashlib, json
import numpy as np
import torch
from scipy.stats import chi2
from sentinel.p12.stream import Decoder, match
from sentinel.download import digest
from .data import CFG, VOCAB, OUT, WORK, save, scene, corpus
from .model import load
from .gate import features, arm
from .score import decode, sweep


def odds(net, h, idx):
    y = net.head(h)
    z = y[:, idx] - torch.logsumexp(torch.cat([y[:, :idx], y[:, idx + 1 :]], 1), 1)
    if net.completion is not None:
        # Require a completed word as well as the correct class.
        z = torch.minimum(z, net.completion(h).flatten())
    return z


@torch.inference_mode()
def scores(chunks, net, front, idx):
    carry = np.empty(0, "f")
    result = []
    for x in chunks:
        raw = np.concatenate([carry, x])
        n = max(0, 1 + (len(raw) - 16384) // 2048)
        for start in range(0, n, 256):
            length = min(n - start, 256)
            data = raw[2048 * start : 2048 * (start + length - 1) + 16384]
            a = front(torch.from_numpy(data))[None, None]
            hidden = net.sequence(a)[-1][0, :, 62::8].mean(-1).T
            assert len(hidden) == length
            result.extend(odds(net, hidden, idx).tolist())
        carry = raw[2048 * n :].copy()
    return np.array(result, dtype=float)


def trial(part, role, word, condition, net, front, minutes, mode="normal"):
    rows = []
    ledger = Counter()

    def chunks():
        for x, twin, events, stats in scene(
            part,
            word,
            role,
            condition,
            minutes if condition in CFG["profiles"] else None,
            mode == "sat",
            mode == "variable",
        ):
            rows.extend(events)
            ledger.update(stats)
            yield twin if mode == "removed" else x

    # Extract cheap gate features with carried state in the same pass.
    blocks = []
    from .gate import levels

    def inputs():
        state = (0.0, 0.0, 0.0, 0, 0)
        for x in chunks():
            f, state = levels(x.astype(float), state)
            blocks.append(f)
            yield x

    z = scores(inputs(), net, front, VOCAB.index(word))
    f = np.concatenate(blocks, axis=1)
    assert len(z) == 1 + (f.shape[1] - 64) // 8
    assert all(e["target"] == e["path"].startswith(word + "/") for e in rows)
    ends = [e["end"] for e in rows if e["target"] and mode != "removed"]
    return dict(
        z=z, f=f, ends=ends, rows=rows, ledger=ledger, hours=f.shape[1] / 225000
    )


def closed(z, live, policy):
    d = Decoder(**policy)
    actual = live.copy()
    cold = ticks = forced = 0
    warm = False
    for i, natural in enumerate(live):
        t = (i + 1) * 256
        if not natural and t > d.until:
            d.sleep()
            warm = False
            continue
        actual[i] = True
        forced += int(not natural)
        if t >= 16384 and t % 2048 == 0:
            cold += int(not warm)
            warm = True
            ticks += 1
            d.step(t, z[(t - 16384) // 2048], bool(natural))
    return d, dict(
        cold=cold,
        ticks=ticks,
        forced_frames=forced,
        duty=float(actual.mean()),
        fft=63 * cold + 8 * (ticks - cold),
    )


def summary(v, policy, gate=None):
    z, ends, hours = v["z"], v["ends"], v["hours"]
    if gate is None:
        d = decode(z, policy)
        work = dict(cold=1, ticks=len(z), fft=63 + 8 * (len(z) - 1))
        assert d.wakes == decode(z, policy, fast=True).wakes
    else:
        d, work = closed(z, arm(v["f"], gate)[0], policy)
    hits = match(ends, d.wakes)
    used = set(hits.values())
    extras = [t for j, t in enumerate(d.wakes) if j not in used]
    events = [r for r in v["rows"] if r["target"]]
    early = late = duplicate = 0
    for t in extras:
        if any(r["onset"] <= t < r["end"] for r in events):
            early += 1
        elif any(e <= t <= e + 8192 for e in ends):
            duplicate += 1
        elif any(8192 < t - e <= 16384 for e in ends):
            late += 1
    delays = [(d.wakes[j] - ends[i]) / 16 for i, j in hits.items()]
    return dict(
        hits=len(hits),
        total=len(ends),
        ids=sorted(hits),
        wakes=d.wakes,
        early=early,
        late=late,
        duplicate=duplicate,
        extras=len(extras),
        suppressed=sorted(d.suppressed),
        counters=d.stats,
        hours=hours,
        rate=len(extras) / hours,
        upper95=chi2.ppf(0.95, 2 * (len(extras) + 1)) / 2 / hours,
        shift=[len(match(ends, d.wakes, s)) for s in (-1280, 1280)],
        delay_ms=np.percentile(delays, [50, 95]).tolist() if delays else [],
        work=work,
    )


def interval(rows, ids):
    speakers = Counter()
    for i, e in enumerate(r for r in rows if r["target"]):
        s = e["path"].split("_nohash_")[0]
        speakers[s] = speakers.get(s, np.zeros(2)) + [1, i in ids]
    counts = np.array(list(speakers.values()))
    draws = counts[
        np.random.default_rng(7319).integers(len(counts), size=(2000, len(counts)))
    ].sum(1)
    return np.quantile(draws[:, 1] / draws[:, 0], [0.025, 0.975]).tolist()


def compact(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(value, allow_nan=False, default=lambda v: v.item()).encode(),
            mtime=0,
        )
    )
    tmp.replace(path)


def evaluate(name, word, role="dev", minutes=None):
    if role != "dev":
        raise ValueError("selection can only read development here")
    torch.set_num_threads(1)
    net, front = load(name)
    part = corpus(WORK)[role]
    minutes = minutes or CFG["dev_minutes"]
    folder = OUT / (name + "_" + word)
    folder.mkdir(exist_ok=True)
    streams = {}
    import pickle

    for condition in CFG["conditions"] + CFG["profiles"]:
        cache = WORK / (folder.name + "_" + condition + ".pkl")
        token = [
            digest(OUT / (name + ".pt")),
            digest(Path(__file__)),
            digest(OUT / "audit.json"),
            minutes,
            role,
            word,
            condition,
        ]
        if cache.exists():
            old, v = pickle.loads(cache.read_bytes())
            if old != token:
                v = None
        else:
            v = None
        if v is None:
            v = trial(part, role, word, condition, net, front, minutes)
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps((token, v)))
            tmp.replace(cache)
        streams[condition] = v
        print(name, word, condition, len(v["z"]), len(v["ends"]), flush=True)
    best, curve = sweep(streams, role)
    p = best["policy"]
    compact(folder / "curve.json.gz", curve)
    save(folder / "choice.json", best)
    print(best, flush=True)
    result = {}
    for c, v in streams.items():
        r = summary(v, p)
        entry = dict(continuous=r, ledger=v["ledger"])
        if v["ends"]:
            entry["interval"] = interval(v["rows"], r["ids"])
            threshold = p.get("medium") if p.get("medium") is not None else p["high"]
            for e in v["rows"]:
                end = e["end"]
                a = max(0, (end - 16384 + 2047) // 2048)
                b = (end + 8192 - 16384) // 2048
                e["peak"] = float(max(v["z"][a : b + 1], default=-1e9))
            entry["below"] = sum(
                e["target"] and e["peak"] < threshold for e in v["rows"]
            )
        else:
            visible = Counter()
            for t in r["wakes"]:
                visible.update(
                    e["path"].split("/")[0]
                    for e in v["rows"]
                    if e["onset"] < t and e["end"] > t - 16384
                )
            entry["visible"] = visible
        for gate in ["G0", "G3", "G4", "G4b", "G4b_fixed"]:
            g = summary(v, p, gate)
            g.update(
                lost=sorted(set(r["ids"]) - set(g["ids"])),
                gained=sorted(set(g["ids"]) - set(r["ids"])),
            )
            entry[gate] = g
        result[c] = entry
        compact(
            folder / (c + ".json.gz"),
            dict(placements=v["rows"], scores=v["z"].tolist()),
        )
    save(folder / "events.json", result)
    for mode in ["removed", "variable", "sat"]:
        diag = {}
        for c in CFG["conditions"]:
            v = trial(part, role, word, c, net, front, minutes, mode)
            diag[c] = dict(events=summary(v, p), ledger=v["ledger"])
        save(folder / (mode + ".json"), diag)
    return best


@torch.no_grad()
def replay(name, word):
    """Run the raw ring and selective cache, checking decision parity on development."""
    from sentinel.p12.network import Cache
    from .timing import costs, latency, service

    folder = OUT / (name + "_" + word)
    p = json.loads((folder / "choice.json").read_text())["policy"]
    net, front = load(name)
    torch.set_num_threads(1)
    dev = corpus(WORK)["dev"]
    result = {}
    idx = VOCAB.index(word)
    jobs = costs(net)
    for c in ["clean", "10", "silence", "W0", "W3"]:
        x, _, events, _ = next(
            scene(dev, word, "dev", c, 1 if c in CFG["profiles"] else None)
        )
        f = features([x])
        z = scores([x], net, front, idx)
        result[c] = {}
        for gate in ["G4", "G4b_fixed"]:
            live = arm(f, gate)[0]
            expect, work = closed(z, live, p)
            ring = np.empty((64, 256), "f")
            decoder = Decoder(**p)
            cache = None
            times = []
            starts = []
            drifts = []
            fft = mac = 0
            for k, frame in enumerate(x.reshape(-1, 256), 1):
                ring[(k - 1) % 64] = frame
                t = k * 256
                natural = bool(live[k - 1])
                if not natural and t > decoder.until:
                    decoder.sleep()
                    cache = None
                    continue
                if k < 64 or k % 8:
                    continue
                cold = cache is None
                if cold:
                    cache = Cache(net)
                count = 64 if cold else 9
                raw = ring[np.arange(k - count, k) % 64].reshape(-1)
                spec = front(torch.from_numpy(raw))[None, None]
                fft += spec.size(2)
                before = cache.mac
                _, layers = cache.update(spec, k - 2)
                mac += cache.mac - before
                value = odds(net, layers[-1][:, :, -1].mean(-1), idx).item()
                drifts.append(abs(value - z[(t - 16384) // 2048]))
                decoder.step(t, value, natural)
                starts.append(cold)
                times.append(t)
            assert decoder.wakes == expect.wakes and fft == work["fft"]
            assert (
                sum(starts) == work["cold"] and decoder.suppressed == expect.suppressed
            )
            row = dict(
                work=work,
                mac=mac,
                peak_error=max(drifts, default=0),
                wakes=decoder.wakes,
            )
            for parallel in [True, False]:
                trace = service(times, starts, [latency(job, parallel) for job in jobs])
                delays = [v["cycles"] for v in trace if "cycles" in v]
                delayed = [
                    v["interrupt"]
                    for v in trace
                    if v["t"] in decoder.wakes and "interrupt" in v
                ]
                dropped = len(times) - len(delays)
                ends = [e["end"] for e in events if e["target"]]
                row["parallel" if parallel else "serial"] = dict(
                    interrupts=delayed,
                    drops=dropped,
                    late=sum(v.get("late", False) for v in trace),
                    max=max(delays, default=0),
                    p95=float(np.percentile(delays, 95)) if delays else 0,
                    hits=len(match(ends, delayed)) if not dropped else None,
                    ideal_hits=len(match(ends, decoder.wakes)),
                )
            result[c][gate] = row
    save(folder / "replay.json", result)
