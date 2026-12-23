"""Development review for a separately authorized fit. No access to held-out roles."""

import json
from collections import Counter

import numpy as np
import torch
from numba import njit
from scipy.stats import beta

from sentinel.p13.data import bounds, encode, scene, sources
from sentinel.p14.core import TARGET, match14
from sentinel.p14.fragments import cases

from .budget import service
from .decode import FIRST, STEP, Decoder, matches
from .model import activity, dense
from .scenes import CFG
from .verify import parity

PRIMARY = ("clean", "20", "10")
NEG = ("silence", "W0", "W1", "W2", "W3")
MODES = ("continuous", "fixed")


@njit
def emit(z, active, threshold):
    """Fast sweep kernel checked against the stateful decoder."""
    ids = np.empty(len(z), np.int64)
    last = -20
    armed = True
    n = 0
    for i, v in enumerate(z):
        if not active[i]:
            continue
        if v < threshold or i - last >= 20:
            armed = True
        if armed and i - last >= 2 and v >= threshold:
            last = i
            armed = False
            ids[n] = i
            n += 1
    return ids[:n]


def cut_counts(meta, peaks, h):
    grouped = {}
    for (path, ctx, valid), peak in zip(meta, peaks, strict=True):
        row = grouped.setdefault(path, {"valid": valid})
        if ctx in row or valid != row["valid"]:
            raise ValueError("ambiguous cut identity")
        row[ctx] = peak >= h
    if len(grouped) != 103 or sum(r["valid"] for r in grouped.values()) != 102:
        raise ValueError("incomplete fragment cohort")
    return [
        sum(
            int(r["speech"] if continued else r["noise"] or r["silence"])
            for r in grouped.values()
            if not subset or r["valid"]
        )
        for subset in (False, True)
        for continued in (False, True)
    ]


def candidate(modes, epoch, threshold):
    hits = [n for m in modes for n in m["hits"]]
    worst = max(n for m in modes for n in m["fa"])
    loss = max(a - b for a, b in zip(modes[0]["hits"], modes[1]["hits"], strict=True))
    ok = (
        min(hits) >= 98
        and worst <= 1
        and loss / 103 <= 0.01
        and all(max(m["cuts"]) <= 1 for m in modes)
    )
    rank = [min(hits), sum(hits), -sum(m["extra"] for m in modes), -worst, -epoch]
    return {
        "epoch": epoch,
        "cutoff": threshold,
        "pass": bool(ok),
        "rank": rank,
        "modes": modes,
    }


def select(points):
    valid = [r for r in points if r["pass"]]
    if not valid:
        return {"status": "failed"}
    return dict(status="development only", **max(valid, key=lambda r: r["rank"]))


def schedule(live, gated, cost):
    mask = live if gated else np.ones_like(live)
    active = np.ascontiguousarray(mask[63::8])
    idx = np.flatnonzero(active)
    cold = [
        j == 0 or not mask[56 + 8 * i : 64 + 8 * i].all() or i != idx[j - 1] + 1
        for j, i in enumerate(idx)
    ]
    stats = service(idx, cold, cost)
    if stats["drops"] or stats["late"]:
        raise ValueError("timed evaluation blocked")
    mapping = dict(zip(idx, stats.pop("interrupts"), strict=True))
    return (
        active,
        mapping,
        dict(
            **stats,
            ticks=len(idx),
            cold=int(sum(cold)),
            fft=8 * len(idx) + 48 * int(sum(cold)),
            duty=float(mask.mean()),
        ),
    )


def collect(net, front, part, c, cost, removed=False):
    chunks = []
    labels = []
    for x, twin, rows, ledger in scene(
        part, "marvin", "dev", c, 60 if c in NEG else None
    ):
        if ledger["mix_post_samples"] or ledger["twin_post_samples"]:
            raise ValueError("clipping")
        chunks.append(twin if removed else x)
        labels.extend(rows)
    ends = [r["end"] for r in labels if r["target"] and not removed]
    if len(ends) != (0 if removed or c in NEG else 103) or (
        c in NEG and len(chunks) != 60
    ):
        raise ValueError("incomplete development run")
    z = dense(net, front, chunks)
    live = activity(chunks)
    if len(z) != len(live[63::8]) or not np.isfinite(z).all():
        raise ValueError("invalid stream")
    return {
        "z": z,
        "live": live,
        "ends": ends,
        "rows": labels,
        "schedules": [schedule(live, g, cost) for g in (False, True)],
    }


@torch.inference_mode()
def controls(net, front, part):
    meta = []
    audio = []
    masks = []
    for p, c, u, x, g, info in cases(part, "marvin"):
        x = encode(x, Counter(), c, g)
        audio.append(x)
        masks.append(activity([x])[63::8])
        meta.append({"path": p, "context": c, "kind": u, "meta": info})
    z = []
    for i in range(0, len(audio), 32):
        pcm = torch.as_tensor(
            np.stack(audio[i : i + 32])[:, 1792:], device=front.mean.device
        )
        z.append(net(front(pcm)[:, None]).cpu().numpy())
    values = np.concatenate(z)
    masks = np.stack(masks)
    if not np.isfinite(values).all() or masks.shape != values.shape:
        raise ValueError("invalid control scores")
    return values, masks, meta


@torch.inference_mode()
def isolated(net, front, part):
    clips = []
    for p in sources(part, "marvin")[0]:
        x = part.read(p, 16000)
        t = bounds(x)[1] + STEP
        clips.append(np.pad(x, (14592, STEP))[t : t + 14592])
    pcm = torch.as_tensor(np.stack(clips), device=front.mean.device)
    _, aux = net(front(pcm)[:, None], auxiliary=True)
    return int((aux[:, 0].argmax(1) == TARGET).sum())


def grid(streams, probes, epoch):
    z, masks, meta = probes
    keys = [
        (i, (r["path"], r["context"], r["meta"]["remaining"] > 0))
        for i, r in enumerate(meta)
        if r["kind"] == "cut" and r["context"] != "legacy"
    ]
    indices, items = zip(*keys, strict=True)
    peaks = [a[list(indices)].max(1) for a in (z, np.where(masks, z, -np.inf))]
    lo, hi, step = CFG["grid"]
    curve = []
    for threshold in np.arange(lo, hi + 2 * step, step):
        h = float(threshold) if threshold <= hi else np.inf
        modes = []
        for g in (0, 1):
            hits, fa = [], []
            extra = 0
            for c in PRIMARY + NEG:
                v = streams[c]
                ticks = emit(v["z"], v["schedules"][g][0], h)
                if c in PRIMARY:
                    count = len(match14(v["ends"], (FIRST + STEP * ticks).tolist()))
                    hits.append(count)
                    extra += len(ticks) - count
                else:
                    fa.append(len(ticks))
            modes.append(
                {
                    "hits": hits,
                    "fa": fa,
                    "extra": extra,
                    "cuts": cut_counts(items, peaks[g], h),
                }
            )
        curve.append(candidate(modes, epoch, h if np.isfinite(h) else None))
    return curve


def details(v, g, h):
    active, mapping, work = v["schedules"][g]
    dec = Decoder(h)
    for i in np.flatnonzero(active):
        dec.observe(int(i), float(v["z"][i]))
    if dec.wakes != emit(v["z"], active, h).tolist():
        raise ValueError("sweep decoder mismatch")
    times = [FIRST + i * STEP for i in dec.wakes]
    interrupts = [mapping[i] for i in dec.wakes]
    ends = v["ends"]
    report = matches(ends, times)
    if ends:
        missed = [
            r
            for i, r in enumerate(r for r in v["rows"] if r["target"])
            if i not in report["ids"]
        ]
        report["miss_scene"] = dict(Counter(r["scene"] for r in missed))
        report["miss_speaker"] = dict(
            Counter(r["path"].split("/")[1].split("_")[0] for r in missed)
        )
        k, n = report["hits"], len(ends)
        report["descriptive_binomial95"] = [
            0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
            1 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
        ]
    return {
        "raw": report,
        "timed": matches(ends, interrupts),
        "work": work,
        "wakes": times,
        "interrupts": interrupts,
    }


def review(net, front, part, out, epoch, cost):
    if epoch not in CFG["review"] or set(part.noise) != {"running_tap"}:
        raise ValueError("development only")
    folder = out / f"dev_{epoch}"
    folder.mkdir()
    streams = {
        c: collect(net, front, part, c, cost) for c in PRIMARY + NEG + ("0", "-5")
    }
    for c in PRIMARY:
        streams[c + "_removed"] = collect(net, front, part, c, cost, True)
    probes = controls(net, front, part)
    arrays = {c + "_" + k: v[k] for c, v in streams.items() for k in ("z", "live")}
    np.savez_compressed(
        folder / "scores.npz", **arrays, probe_z=probes[0], probe_live=probes[1]
    )

    def write(name, value):
        (folder / name).write_text(
            json.dumps(value, allow_nan=False, default=lambda x: x.item())
        )

    write(
        "meta.json",
        {"rows": {k: v["rows"] for k, v in streams.items()}, "probes": probes[2]},
    )
    curve = grid(streams, probes, epoch)
    write("curve.json", curve)
    pick = max(curve, key=lambda r: (r["pass"], r["rank"]))
    h = pick["cutoff"] if pick["cutoff"] is not None else np.inf
    lo, hi, _ = CFG["grid"]
    score_range = [
        min(float(v["z"].min()) for v in streams.values()),
        max(float(v["z"].max()) for v in streams.values()),
    ]
    checks = {}
    for c in ("clean", "10", "W3"):
        x = next(scene(part, "marvin", "dev", c, 1 if c == "W3" else None))[0]
        checks[c] = parity(net, front, x)
    write(
        "report.json",
        {
            "point": pick,
            "diagnostic_only": not pick["pass"],
            "parity": checks,
            "score_range": score_range,
            "saturation": score_range[0] < lo or score_range[1] > hi or h in (lo, hi),
            "isolated": isolated(net, front, part),
            "voices": len(
                {
                    r["path"].split("/")[1].split("_")[0]
                    for v in streams.values()
                    for r in v["rows"]
                    if r["target"]
                }
            ),
            "noise_sources": len(part.noise),
            "results": {
                c: {mode: details(v, g, h) for g, mode in enumerate(MODES)}
                for c, v in streams.items()
            },
        },
    )
    return pick
