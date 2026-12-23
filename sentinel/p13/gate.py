"""Causal time-domain gate. Numba accelerates simulation only."""

from collections import Counter
import csv
import numpy as np
from numba import njit
from .data import WORK, OUT, corpus, rms, circular, bed, bounds, pcm, save, CFG, encode

ARMS = ["G0", "G1", "G2", "G3", "G4", "G4b", "G4b_fixed"]


@njit(cache=True)
def fixed(x, prev=0, y=0):
    out = np.empty(len(x), np.int32)
    for i in range(len(x)):
        v = int(x[i])
        y = min(8388607, max(-8388608, ((v - prev) << 6) + y - (y >> 6)))
        prev = v
        out[i] = y
    return out, prev, y


@njit(cache=True)
def levels(x, state):
    # Parallel feature extraction is for comparing alternatives only.
    out = np.empty((5, len(x) // 256))
    prev, a, b, qprev, q = state
    for i in range(out.shape[1]):
        l = diff = aa = bb = ff = 0.0
        for k in range(256):
            v = float(x[256 * i + k])
            delta = v - prev
            a = delta + 0.98 * a
            b = delta + (63 / 64) * b
            u = int(min(32767, max(-32768, round(v * 32768))))
            q = max(
                -8388608, min(8388607, ((u - int(qprev)) << 6) + int(q) - (int(q) >> 6))
            )
            qprev = u
            l += abs(v)
            aa += abs(a)
            bb += abs(b)
            ff += abs(q) / 2097152.0
            if k:
                diff += abs(delta)
            prev = v
        out[:, i] = np.array([l / 256, aa / 256, bb / 256, ff / 256, diff / 255])
    return out, (prev, a, b, qprev, q)


def features(chunks):
    state = (0.0, 0.0, 0.0, 0, 0)
    tail = np.empty(0)
    result = []
    for x in chunks:
        raw = np.concatenate([tail, x])
        y, state = levels(raw, state)
        result.append(y)
        tail = raw[y.shape[1] * 256 :].copy()
    return np.concatenate(result, axis=1)


@njit(cache=True)
def schedule(x, diff, g, ratio=1.55):
    floor = 0.0
    high = age = nr = edges = updates = selects = comp = 0
    end = -1
    mn = 1e6
    mx = 0.0
    live = np.zeros(len(x), np.bool_)
    reasons = np.zeros(len(x), np.int8)
    floor_log = np.empty(len(x))
    timer = np.empty(len(x), np.int32)
    # Sorted trailing window, maintain with linear search plus shifts.
    ring = np.empty(63)
    for i, v in enumerate(x):
        if g == 0:
            if v > 0.0012 and diff[i] > 1.15 * v:
                nr += 1
                mn = min(mn, v)
                mx = max(mx, v)
                if nr == 16:
                    if mx < 1.45 * mn:
                        floor = max(floor, mn)
                        updates += 1
                    nr = 0
            else:
                nr = 0
            if nr == 0:
                mn = 1e6
                mx = 0.0
        else:
            n = min(i, 63)
            if i >= 63:
                old = x[i - 63]
                a = 0
                while ring[a] != old:
                    a += 1
                comp += a + 1
                for j in range(a, 62):
                    ring[j] = ring[j + 1]
                n = 62
            while n and ring[n - 1] > v:
                ring[n] = ring[n - 1]
                n -= 1
                comp += 1
            ring[n] = v
            if i >= 62:
                stationary = False
                if g != 2:
                    s = ss = 0.0
                    for j in range(i - 47, i + 1):
                        s += x[j]
                        ss += x[j] ** 2
                    mean = s / 48
                    stationary = np.sqrt(max(0.0, ss / 48 - mean**2)) <= 0.20 * max(
                        mean, 1e-10
                    )
                if stationary or (g >= 2 and age >= 96):
                    selects += 1
                    if ring[6] > floor:
                        floor += (ring[6] - floor) / (8 if stationary else 32)
                        updates += 1
        loud = v > ratio * floor + 0.0012
        if not loud:
            floor += 0.035 * (v - floor)
        high = high + 1 if loud else 0
        if high == 2:
            edges += 1
            end = max(end, i + 80)
        if high >= 2:
            end = max(end, i + 32)
        live[i] = i <= end
        age = age + 1 if live[i] else 0
        reasons[i] = 2 if high == 2 else (3 if high > 2 else (1 if live[i] else 0))
        floor_log[i] = floor
        timer[i] = max(0, end - i)
    return live, reasons, floor_log, timer, edges, updates, selects, comp


def arm(f, name):
    g = ARMS.index(name) if name in ARMS else 7
    return schedule(
        f[min(3, max(0, g - 3))], f[4], g, 1.75 if name == "adjusted" else 1.55
    )


def summarize(f, name):
    live, reasons, floor, timer, edges, updates, sel, comp = arm(f, name)
    idx = np.flatnonzero(live[63::8]) * 8 + 63
    starts = np.cumsum(live & ~np.r_[False, live[:-1]])
    cold = len(np.unique(starts[idx]))
    n = len(idx)
    transitions = np.flatnonzero(np.diff(np.r_[False, live, False].astype(int)))
    durations = np.diff(transitions)[::2]
    trace = [
        [int(i), float(floor[i]), int(timer[i]), int(reasons[i])]
        for i in sorted(set([0, 62, 95, len(live) - 1] + transitions[:8].tolist()))
        if i < len(live)
    ]
    return dict(
        frames=len(live),
        active=int(live.sum()),
        duty=float(live.mean()),
        ticks=n,
        cold=cold,
        edges=edges,
        updates=updates,
        p10_reads=sel,
        search=comp,
        reasons=np.bincount(reasons, minlength=4).tolist(),
        fft=63 * cold + 8 * (n - cold),
        trace=trace,
        active_frames_p50_p95_max=np.percentile(durations, [50, 95, 100]).tolist()
        if len(durations)
        else [],
    )


def tapes(parts):
    rng = np.random.default_rng(100)
    white = rng.standard_normal(960000)
    a = np.fft.rfft(white)
    a[0] = 0
    a[1:] /= np.sqrt(np.arange(1, len(a)))
    pink = np.fft.irfft(a)
    t = np.arange(len(white)) / 16000
    out = {
        "pink": pink,
        "white": white,
        "tone": np.sin(2 * np.pi * 125 * t),
        "tap": parts["dev"].noise["running_tap"],
        "dishes": circular(parts["test"].noise["doing_the_dishes"]),
        "recorded_pink": circular(parts["test"].noise["pink_noise"]),
        "recorded_white": circular(parts["train"].noise["white_noise"]),
        "tap_second": parts["cal"].noise["running_tap"],
        "tone_shift": np.cos(2 * np.pi * 125 * t),
        "silence": np.zeros_like(t),
    }
    return {k: v * (0.012 / max(1e-12, rms(v))) for k, v in out.items()}


def noise_chunks(parts, bank, name, minutes):
    if name == "W0":
        tapes = [circular(x) for x in parts["test"].noise.values()]
        tapes = [x / rms(x) for x in tapes]
        for k in range(minutes):
            idx = np.arange(k * 960000, (k + 1) * 960000)
            yield (
                sum(x[idx % len(x)] for x in tapes) * (0.012 / np.sqrt(2))
            ).astype("f")
    else:
        v = bank[name]
        for k in range(minutes):
            if len(v) == 960000:
                yield v
            else:
                yield v[np.arange(k * 960000, (k + 1) * 960000) % len(v)]


def pilot(parts, bank):
    tests = {}
    rng = np.random.default_rng(7319)
    for word in CFG["words"]:
        clips = []
        seen = set()
        for p in np.random.default_rng(7319).permutation(
            sorted(p for p in sum(parts["train"].words, []) if p.startswith(word + "/"))
        ):
            sp = p.split("_nohash_")[0]
            if sp in seen:
                continue
            w = parts["train"].read(p, 16000)
            a, b = bounds(w)
            if rms(w[a:b]) == 0:
                continue
            seen.add(sp)
            clips.append((w, a, b))
            if len(clips) == 100:
                break
        for source in ["bike", "W0"]:
            if source == "bike":
                v = parts["train"].noise["exercise_bike"]
                noise = np.resize(v, 4800000) * (0.012 / rms(v))
            else:
                noise = np.concatenate(list(noise_chunks(parts, bank, "W0", 5)))
            for snr in [10, 0]:
                x = noise.astype(float)
                ends = []
                for i, (w, a, b) in enumerate(clips):
                    t = (1 + 3 * i) * 16000
                    x[t : t + 16000] += (
                        w * 10 ** (snr / 20) * rms(noise[t + a : t + b]) / rms(w[a:b])
                    )
                    ends.append(t + b)
                ledger = Counter()
                encode(x, ledger, "pilot")
                x *= min(1, 0.98 / max(abs(x)))
                f = features([x])
                res = {}
                for name in ARMS:
                    live = arm(f, name)[0]
                    ticks = np.flatnonzero(live[63::8]) * 2048 + 16384
                    res[name] = sum(
                        bool(((ticks >= e) & (ticks <= e + 8192)).any()) for e in ends
                    )
                tests[f"{word}_{source}_{snr}"] = dict(opportunity=res, ledger=ledger)
    return tests


def run():
    parts = corpus(WORK)
    bank = tapes(parts)
    report = {}
    for name in ["W0", *bank]:
        f = features(noise_chunks(parts, bank, name, 600))
        report[name] = {a: summarize(f, a) for a in ARMS}
        if name == "W0":
            report["first_minute"] = {a: summarize(f[:, :3750], a) for a in ARMS}
        print(
            name,
            [
                (a, round(v["duty"], 5), v["ticks"], v["cold"])
                for a, v in report[name].items()
            ],
            flush=True,
        )
        save(OUT / "gate.json", report)
    save(OUT / "opportunity.json", pilot(parts, bank))


def vectors():
    tests = {
        "impulse": [32767] + [0] * 1000,
        "negative": [-32768] + [0] * 1000,
        "dc": [8192] * 1024 + [0] * 1024,
        "steps": [-32768] * 512 + [32767] * 512 + [-32768] * 512 + [0] * 1024,
        "zero": [0] * 512,
    }
    report = {}
    with (OUT / "golden.csv").open("w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["case", "index", "pcm16", "state_q21", "float63", "float98"])
        for name, x in tests.items():
            y = fixed(np.array(x, np.int16))[0]
            a = b = 0.0
            prev = 0
            err = []
            for i, (u, q) in enumerate(zip(x, y)):
                a = (u - prev) / 32768 + 0.98 * a
                b = (u - prev) / 32768 + (63 / 64) * b
                prev = u
                w.writerow([name, i, u, q, b, a])
                err.append(abs(q / 2097152.0 - b))
            report[name] = dict(
                peak=int(abs(y).max()), final=int(y[-1]), error=max(err)
            )
    save(OUT / "fixed.json", report)


def probes():
    rng = np.random.default_rng(100)
    t = np.arange(16000 * 30) / 16000
    fan = 0.005 * np.sin(2 * np.pi * 83 * t) + 0.001 * rng.normal(size=len(t))
    cases = {
        "fan": fan,
        "level_step": fan * np.where(t < 10, 0.1, np.where(t < 20, 4, 0.2)),
        "held_harmonics": fan
        + (t > 2)
        * (t < 20)
        * (0.04 * np.sin(2 * np.pi * 155 * t) + 0.02 * np.sin(2 * np.pi * 310 * t)),
    }
    part = corpus(WORK)["train"]
    for word in CFG["words"]:
        w = part.read(sources_for_probe(part, word), 16000)
        x = fan.copy()
        for s in range(2, 20):
            x[16000 * s : 16000 * (s + 1)] += w
        x[20 * 16000 : 21 * 16000] += 0.15 * w
        cases[word + "_repeat_quiet"] = x
        level = cases["level_step"].copy()
        for s in [11, 14, 21]:
            level[s * 16000 : (s + 1) * 16000] += 0.15 * w
        cases[word + "_after_step"] = level
    report = {}
    for label, x in cases.items():
        ledger = Counter()
        f = features([encode(x, ledger, "probe")])
        report[label] = {"ledger": ledger}
        for name in ARMS + ["adjusted"]:
            live = arm(f, name)[0]
            row = summarize(f, name)
            row["sleep_after_20s_ms"] = next(
                (16 * i for i, b in enumerate(live[1250:]) if not b), None
            )
            if "_" in label and label.split("_")[0] in CFG["words"]:
                w = part.read(sources_for_probe(part, label.split("_")[0]), 16000)
                start, stop = bounds(w)
                ticks = np.flatnonzero(live[63::8]) * 2048 + 16384
                row["missed_seconds"] = [
                    s
                    for s in ([11, 14, 21] if "after" in label else list(range(2, 21)))
                    if not (
                        (ticks >= 16000 * s + stop) & (ticks <= 16000 * s + stop + 8192)
                    ).any()
                ]
            report[label][name] = row
    save(OUT / "probes.json", report)


def sources_for_probe(part, word):
    return next(p for p in sum(part.words, []) if p.startswith(word + "/"))

def reproduce():
    data=corpus(WORK)
    bank=tapes(data)
    output={}
    for k in ['recorded_pink','dishes','pink','white','tone']:
        x=next(noise_chunks(data,bank,k,1))
        f=features([x])
        output[k]={n:summarize(f,n)['duty'] for n in ARMS}
    for k,x in data['test'].noise.items():
        x=x[:960000]
        f=features([x*(.012/rms(x))])
        output['isolated_'+k]={n:summarize(f,n)['duty'] for n in ARMS}
    print(output)
    save(OUT/'excerpts.json',output)
