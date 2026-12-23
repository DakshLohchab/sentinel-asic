"""Causal dense evaluation, actual closed loop and development-only search."""

from collections import Counter
import json, gzip
import numpy as np
import torch
from scipy.stats import chi2
from .core import CFG, TARGET, OUT, match14, save
from .model import Cache, word
from sentinel.p13.data import scene, sources, bounds, encode
from sentinel.p13.gate import levels, arm, features
from sentinel.p12.stream import Decoder


def write_trace(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(record, default=lambda x: x.item(), allow_nan=False).encode(),
            mtime=0,
        )
    )
    tmp.replace(path)


@torch.inference_mode()
def scores(net, front, chunks):
    """At t=16384 only the trailing 57 hops contribute to the pair."""
    carry = np.empty(0, "f")
    out = []
    for chunk in chunks:
        x = np.concatenate([carry, chunk])
        n = max(0, 1 + (len(x) - 16384) // 2048)
        if n:
            y = torch.from_numpy(x[1792 : 16384 + (n - 1) * 2048]).to(front.mean.device)
            spec = front(y)[None, None]
            h = net.pair(spec)
            z = word(net.head(h)).flatten()
            q = (
                net.completion(h).flatten()
                if net.completion is not None
                else torch.zeros_like(z)
            )
            assert len(z) == n
            out.append(torch.stack([z, q], 1).cpu().numpy())
        carry = x[n * 2048 :].copy()
    return np.concatenate(out)


def collect(net, front, part, role, c, minutes=60, removed=False):
    rows = []
    blocks = []
    ledger = Counter()

    def generate():
        state = (0.0, 0.0, 0.0, 0, 0)
        for x, twin, labels, stats in scene(
            part, "marvin", role, c, minutes if c in CFG["profiles"] else None
        ):
            ledger.update(stats)
            rows.extend(labels)
            if removed:
                x = twin
            f, state = levels(x.astype(float), state)
            blocks.append(f)
            yield x

    z = scores(net, front, generate())
    live = arm(np.concatenate(blocks, 1), "G4b_fixed")[0]
    assert len(live) == len(blocks) * 3750 and len(z) == 1 + (len(live) - 64) // 8
    return dict(
        z=z,
        live=live,
        hours=len(blocks) / 60,
        ends=[r["end"] for r in rows if r["target"] and not removed],
        rows=rows,
        ledger=ledger,
    )


def effective(z, policy):
    q = z[:, 0]
    if policy.get("completion") is not None:
        q = np.where(z[:, 1] >= policy["completion"], q, -1e9)
    return q


def decoder(p):
    return Decoder(p["high"], p.get("medium"), low=p.get("low", -4), refractory=2)


def rollout(v, p, gated):
    d = decoder(p)
    q = effective(v["z"], p)
    times = []
    cold = []
    indices = []
    forced = forced_frames = 0
    if not gated:
        for i, x in enumerate(q):
            d.step(16384 + i * 2048, x)
        times = list(range(16384, 16384 + 2048 * len(q), 2048))
        indices = list(range(len(q)))
        cold = [True] + [False] * (len(q) - 1)
        duty = 1.0
    else:
        reset = True
        for k, natural in enumerate(v["live"], 1):
            t = k * 256
            if not natural and t > d.until:
                d.sleep()
                reset = True
                continue
            forced_frames += int(not natural)
            if k >= 64 and k % 8 == 0:
                i = (k - 64) // 8
                times.append(t)
                indices.append(i)
                cold.append(reset)
                reset = False
                forced += int(not natural)
                d.step(t, q[i], natural)
        duty = float((v["live"].sum() + forced_frames) / len(v["live"]))
    return d, dict(
        times=times,
        indices=indices,
        cold=cold,
        forced=forced,
        forced_frames=forced_frames,
        duty=duty,
        fft=48 * sum(cold) + 8 * len(times),
    )


@torch.inference_mode()
def ring(net, front, x, p):
    """Independent frame loop, no spectrum or neural execution while idle."""
    live = arm(features([x]), "G4b_fixed")[0]
    buf = np.empty((64, 256), "f")
    cache = Cache(net)
    d = decoder(p)
    trace = []
    ticks = []
    fft = 0
    for k, frame in enumerate(x.reshape(-1, 256), 1):
        t = k * 256
        buf[(k - 1) % 64] = frame
        natural = bool(live[k - 1])
        if not natural and t > d.until:
            d.sleep()
            if cache.last is not None:
                cache.reset()
            continue
        if k < 64 or k % 8:
            continue
        count = 57 if cache.last is None else 9
        seq = buf[np.arange(k - count, k) % 64].reshape(-1)
        mel = front(torch.from_numpy(seq).to(front.mean.device))[None, None]
        fft += count - 1
        y, h = cache.step(mel, k - 2)
        row = [
            float(word(y).item()),
            float(net.completion(h).item()) if net.completion is not None else 0.0,
        ]
        trace.append(row)
        ticks.append(t)
        d.step(t, effective(np.asarray([row]), p)[0], natural)
    return d, ticks, np.asarray(trace).reshape(-1, 2), fft


def parity(net, front, x, p):
    z = scores(net, front, [x])
    rng = np.random.default_rng(7319)
    pieces = np.split(x, np.sort(rng.integers(len(x), size=49)))
    alt = scores(net, front, pieces)
    np.testing.assert_allclose(z, alt, rtol=0, atol=1e-4)
    v = dict(z=z, live=arm(features(pieces), "G4b_fixed")[0])
    d, w = rollout(v, p, True)
    raw, t, trace, fft = ring(net, front, x, p)
    error = abs(z[w["indices"]] - trace)
    assert (
        fft == w["fft"]
        and t == w["times"]
        and d.wakes == raw.wakes
        and d.suppressed == raw.suppressed
    )
    np.testing.assert_allclose(z[w["indices"]], trace, rtol=0, atol=1e-4)
    return dict(
        ticks=len(t),
        cold=sum(w["cold"]),
        fft=fft,
        wakes=d.wakes,
        max_error=float(error.max(initial=0)),
        chunk_error=float(abs(z - alt).max(initial=0)),
    )


@torch.inference_mode()
def isolated(net, front, part):
    paths = sources(part, "marvin")[0]
    result = {}
    for age in [-2048, 0, 2048, 4096]:
        frames = []
        for path in paths:
            x = part.read(path, 16000)
            end = bounds(x)[1] + age
            frames.append(np.pad(x, (14592, 4096))[end : end + 14592])
        y = net(
            front(torch.from_numpy(np.stack(frames)).to(front.mean.device))[:, None]
        )
        result[str(age)] = dict(
            n=len(paths),
            top1=int((y.argmax(1) == TARGET).sum()),
            median=float(word(y).median()),
        )
    return result


def screen(streams, p):
    hits = []
    rates = []
    for c in CFG["conditions"][:3] + CFG["profiles"]:
        v = streams[c]
        z = effective(v["z"], p)
        # Replay every neighborhood that could contain a decision, until timeout.
        d = decoder(p)
        last = -1
        for i in np.flatnonzero(z >= p.get("medium", p["high"])).tolist():
            for j in range(max(i, last + 1), min(len(z), i + 21)):
                d.step(16384 + j * 2048, z[j])
                last = j
        if c in CFG["profiles"]:
            rates.append(len(d.wakes) / v["hours"])
        else:
            hits.append(len(match14(v["ends"], d.wakes)) / len(v["ends"]))
    return dict(
        policy=p,
        hits=hits,
        rates=rates,
        rank=[max(rates) <= 1, min(hits), sum(hits), -max(rates), "medium" not in p],
    )


def search(streams, role="dev", completion=False, family=None, short=False):
    if role not in ("dev", "cal"):
        raise ValueError("selection forbidden")
    curve = []
    for tc in [-2, 0, 1, 2, 3, 4] if completion else [None]:
        for h in np.arange(-2, 18.01, 1 if short else 0.25):
            for margin in (None, 2, 4):
                if family is not None and margin != family:
                    continue
                p = dict(high=float(h), low=-8)
                if margin:
                    p["medium"] = float(h - margin)
                if tc is not None:
                    p["completion"] = tc
                curve.append(screen(streams, p))
    if not completion:
        curve.append(screen(streams, dict(high=1e9)))
    return max(curve, key=lambda a: a["rank"]), curve


def checkpoint_metric(net, front, part):
    net.eval()
    q = isolated(net, front, part)
    trials = {
        c: collect(net, front, part, "dev", c, 4)
        for c in CFG["conditions"][:3] + CFG["profiles"]
    }
    point, _ = search(trials, short=True)
    return dict(isolated=q, point=point)
