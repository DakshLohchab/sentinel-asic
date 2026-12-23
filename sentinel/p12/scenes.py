"""Reproducible minute plans with paired, pre-saturation target stems."""

import json
from pathlib import Path
import numpy as np
from sentinel.p11.bench import bounds, circular, corpus, tapered, FS
from sentinel.download import digest, SHA


def check_segments(parts):
    seen = {}
    for role, split in parts.items():
        for item in split.get("noise", {}).values():
            intervals = seen.setdefault(item["sha"], [])
            if any(
                max(lo, item["start"]) < min(hi, item["end"]) for lo, hi in intervals
            ):
                raise ValueError("shared noise samples")
            intervals.append((item["start"], item["end"]))


def sources(out, cfg):
    if not Path("data/v2/.ready").exists():
        raise FileNotFoundError(
            "prepare verified Speech Commands V2 with python -m sentinel.download"
        )
    archive = Path("data/downloads/speech_commands_v0.02.tar.gz")
    if digest(archive) != SHA:
        raise ValueError("archive digest")
    parts = corpus(out)
    if digest(out / "partitions.json") != cfg["splits"]:
        raise ValueError("split changed")
    check_segments(json.loads((out / "partitions.json").read_text()))
    import hashlib

    manifest = hashlib.sha256()
    seen = {}
    for role, part in parts.items():
        for path in sum(part.words, []):
            h = digest(part.root / path)
            if seen.setdefault(h, role) != role:
                raise ValueError("duplicate audio across roles")
            manifest.update((path + h).encode())
    return parts, manifest.hexdigest()


def plan(profile, rng):
    if profile in ("silence", "W0"):
        return []
    if profile == "W1":
        return [(10 * i + rng.uniform(1, 8), False, "sparse") for i in range(6)]
    if profile == "W2":
        return [
            (15 * i + 1 + t, False, "burst")
            for i in range(4)
            for t in np.cumsum([0, *rng.uniform(0.45, 1.05, 4)])
        ]
    if profile == "W3":
        return [
            (0.4 + i * 58.3 / 36 + rng.uniform(-0.2, 0.2), False, "dense")
            for i in range(37)
        ]
    events = []
    for i, start in enumerate(range(1, 60, 6)):
        label = [
            "single",
            "pair",
            "interrupt",
            "late",
            "overlap",
            "fragment",
            "transient",
        ][i % 7]
        if label == "late":
            start += 1.8
        events.append((start, True, label))
        if label == "pair":
            events.append((start + rng.uniform(0.65, 1.16), True, label))
        if label in ("interrupt", "overlap", "fragment"):
            events.append(
                (
                    start
                    + {"interrupt": -0.55, "overlap": 0.16, "fragment": -0.29}[label],
                    False,
                    label,
                )
            )
    return sorted(events)


def rms(x):
    return np.sqrt(np.mean(x.astype(float) ** 2))


def scenes(part, role, condition, minutes=None):
    target = minutes is None
    rng = np.random.default_rng(
        7319
        + 100 * ["train", "dev", "cal", "test"].index(role)
        + (0 if target else ["silence", "W0", "W1", "W2", "W3"].index(condition) + 1)
    )
    go, other = [rng.permutation(v).tolist() for v in part.words]
    tapes = [circular(x) for x in part.noise.values()]
    n = 60 * FS
    i = j = k = 0
    while i < len(go) if target else k < minutes:
        bed = sum(
            np.take(t, np.arange(k * n, (k + 1) * n), mode="wrap") / max(1e-9, rms(t))
            for t in tapes
        ) / np.sqrt(len(tapes))
        base = np.zeros(n)
        stem = np.zeros(n)
        occupancy = np.zeros(n, int)
        meta = []
        for sec, is_go, scene in plan(condition, rng):
            if is_go:
                if i == len(go):
                    continue
                name = go[i]
                i += 1
            else:
                name = other[j % len(other)]
                j += 1
            x = tapered(part.read(name, FS))
            if scene == "fragment" and not is_go:
                x[4800:] = 0
            a, b = bounds(x)
            start = int(sec * FS)
            gain = 10 ** rng.uniform(-0.3, 0.3)
            if scene == "transient":
                base[start - 3200 : start] += rng.normal(0, 0.06, 3200) * np.hanning(
                    3200
                )
            source = stem if is_go else base
            source[start : start + FS] += gain * x
            occupancy[start + a : start + b] += 1
            meta.append(
                dict(
                    path=name,
                    go=is_go,
                    scene=scene,
                    start=start,
                    onset=start + a,
                    end=start + b,
                    censored=a == 0 or b >= FS,
                    level=rms(x[a:b]) * gain,
                )
            )
        snr = condition if target else [20, 10, 0, -5][k % 4]
        active = occupancy > 0
        if condition in ("silence", "clean"):
            bed *= 0
        elif not active.any():
            bed *= 0.012
        else:
            bed *= (
                rms((base + stem)[active])
                * 10 ** (-int(snr) / 20)
                / max(1e-10, rms(bed[active]))
            )
        twin = base + bed
        audio = twin + stem
        if not np.allclose(audio - twin, stem, atol=1e-12):
            raise ValueError("twin mismatch")
        for row in meta:
            region = slice(row["onset"], row["end"])
            noise = rms(bed[region])
            row.update(
                overlap=bool((occupancy[region] > 1).any()),
                snr_db=float(20 * np.log10(row["level"] / noise))
                if noise and row["level"]
                else None,
            )
            for key in ("start", "onset", "end"):
                row[key] += k * n
        yield (
            audio.astype("f"),
            twin.astype("f"),
            meta,
            dict(
                clipped=int((abs(audio) > 1).sum()),
                occupied=int(active.sum()),
                overlap=int((occupancy > 1).sum()),
            ),
        )
        k += 1


def pcm16(x):
    return np.clip(np.rint(x * 32768), -32768, 32767) / 32768


def preflight(data, role, cfg):
    """Measure scheduled opportunity without invoking any recognizer."""
    from .audit import bound
    from .stream import match

    results = {}
    for key in cfg["conditions"]:
        rows = []
        samples = 0
        for audio, _, meta, _ in scenes(data, role, key):
            samples += len(audio)
            rows.extend(w for w in meta if w["go"])
        ends = [w["end"] for w in rows]
        ticks = np.arange(16384, samples + 1, 2048)
        matched = match(ends, ticks)
        visible = 0
        for w in rows:
            t = ticks[ticks.searchsorted(w["end"]) :][:1]
            visible += int(
                len(t) > 0
                and t[0] <= w["end"] + 8192
                and min(w["end"], t[0]) - max(w["onset"], t[0] - 16384)
                >= 0.9 * (w["end"] - w["onset"])
            )
        results[key] = dict(
            total=len(rows),
            assignable=len(matched),
            visible90=visible,
            close=sum(w["scene"] == "pair" for w in rows),
            censored=sum(w["censored"] for w in rows),
            ceilings=[
                bound(sorted(ends), ticks, 2048 * g, False, 0, 8192)
                for g in cfg["refractory_ticks"]
            ],
        )
    return results
