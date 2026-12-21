"""Source-paired V2 controls. One independent trial per recording and context."""

from collections import Counter
import numpy as np
from scipy.stats import beta
from .stream import scores, rollout, features, arm
from sentinel.p13.data import sources, bounds, encode, rms


def cases(part, word):
    rng = np.random.default_rng(7319)
    yes, no = sources(part, word)
    others = [p for p in no if not p.startswith(("marvin/", "go/"))]
    tape = next(iter(part.noise.values()))
    for j, path in enumerate(yes):
        x = part.read(path, 16000)
        a, b = bounds(x)
        cut = max(0, b - int(rng.integers(1600, max(1600, min(4000, b - a - 320)) + 1)))
        stop = 16000 + int(rng.integers(-1024, 1024)) + b
        left = int(rng.integers(len(tape) - 48000))
        noise = tape[left : left + 48000].copy()
        noise *= 0.012 / max(1e-10, rms(noise))
        another = others[rng.integers(len(others))]
        talk = part.read(another, 16000)
        talk = talk[bounds(talk)[0] :]
        talk[:80] *= np.linspace(0, 1, 80)
        level = float(10 ** rng.uniform(-0.3, 0.3))
        for context in ["silence", "noise", "speech"]:
            base = noise.copy() if context == "noise" else np.zeros(48000, "f")
            if context == "speech":
                n = min(len(talk), 48000 - stop)
                base[stop : stop + n] += talk[:n] * 0.45
            pair = []
            for end in [b, cut]:
                y = base.copy()
                seg = x[:end].copy()
                fade = min(80, len(seg))
                if fade:
                    seg[-fade:] *= np.linspace(1, 0, fade)
                y[stop - end : stop] += seg * level
                pair.append(y)
            gain = min(1, 0.98 / max(1e-12, max(abs(v).max() for v in pair)))
            for u, y in zip(["full", "cut"], pair):
                yield (
                    path,
                    context,
                    u,
                    y,
                    gain,
                    dict(
                        end=stop,
                        cut_samples=b - cut,
                        removed_rms=rms(x[cut:b]),
                        remaining=max(0, cut - a),
                        other=another if context == "speech" else None,
                    ),
                )
        old = x.copy()
        old[max(a, b - 2048) :] = 0
        yield (
            path,
            "legacy",
            "cut",
            np.pad(old, (16000, 16000)),
            None,
            dict(end=16000 + max(a, b - 2048)),
        )


def probes(net, front, part, word):
    ledger = Counter()
    records = []
    batch = []

    def flush():
        # Batched independent trials. No leakage across sources or arms.
        import torch
        from .model import word as odds

        with torch.inference_mode():
            raw = np.stack([r[3] for r in batch])
            h = net.pair(
                front(torch.from_numpy(raw[:, 1792:]).to(front.mean.device))[:, None]
            )
            z = odds(net.head(h))
            q = (
                net.completion(h).squeeze(-1)
                if net.completion is not None
                else torch.zeros_like(z)
            )
            values = torch.stack((z, q), -1).cpu().numpy()
        for (p, c, u, x, meta), v in zip(batch, values):
            live = arm(features([x]), "G4b_fixed")[0]
            records.append(dict(path=p, context=c, kind=u, meta=meta, live=live, z=v))
        batch.clear()

    for p, c, u, x, gain, meta in cases(part, word):
        batch.append((p, c, u, encode(x, ledger, c + "_" + u, gain), meta))
        if len(batch) == 32:
            flush()
    if batch:
        flush()
    return records, ledger


def fragment_rates(records, p, gated, trace=False):
    cohorts = {
        k: {}
        for k in [
            "aborted",
            "continued",
            "legacy",
            "full_silence",
            "full_noise",
            "full_speech",
        ]
    }
    rows = []
    for v in records:
        ctx = v["context"]
        group = (
            "full_" + ctx
            if v["kind"] == "full"
            else "legacy"
            if ctx == "legacy"
            else "continued"
            if ctx == "speech"
            else "aborted"
        )
        d, _ = rollout(v, p, gated)
        trial = cohorts[group]
        trial[v["path"]] = bool(d.wakes) or trial.get(v["path"], False)
        if trace:
            rows.append(
                dict(
                    path=v["path"],
                    group=group,
                    context=ctx,
                    meta=v["meta"],
                    wakes=d.wakes,
                )
            )
    report = {}
    for k, trials in cohorts.items():
        n = len(trials)
        h = sum(trials.values())
        report[k] = dict(
            sources=n,
            triggered=h,
            rate=h / n,
            upper95=1.0 if h == n else float(beta.ppf(0.95, h + 1, n - h)),
        )
    usable = [
        r
        for r in records
        if r["kind"] == "cut"
        and r["context"] != "legacy"
        and r["meta"]["remaining"] > 0
    ]
    nonempty = {r["path"] for r in usable}
    for k in ("aborted", "continued"):
        n = len(nonempty)
        h = sum(cohorts[k][name] for name in nonempty)
        report[k + "_nonempty"] = dict(
            sources=n,
            triggered=h,
            rate=h / n,
            upper95=1.0 if h == n else float(beta.ppf(0.95, h + 1, n - h)),
        )
    return report, rows


def audit_pairs(part, word):
    ledger = Counter()
    pairs = {}
    for path, context, kind, x, g, meta in cases(part, word):
        u = encode(x, ledger, context + "_" + kind, g)
        assert abs(u).max() < 0.981
        if context == "legacy":
            continue
        if kind == "full":
            prior = u
            continue
        assert np.array_equal(prior[meta["end"] :], u[meta["end"] :])
        pairs[path] = meta
    return dict(
        n=len(pairs),
        no_energy=sum(r["removed_rms"] <= 1e-10 for r in pairs.values()),
        empty_prefix=sum(r["remaining"] <= 0 for r in pairs.values()),
        short=sum(r["cut_samples"] < 1600 for r in pairs.values()),
        ledger=ledger,
    )
