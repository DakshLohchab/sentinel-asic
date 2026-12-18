"""Batched continuous scoring, calibrated policies and locked paired runs."""

import json
import numpy as np
import torch
from scipy.stats import chi2
from .stream import Decoder, score, match, listen, rollout
from .scenes import scenes, pcm16
from sentinel.p11.bench import Benchmark, match as old_match
from sentinel.p11.models import frame_features, Verifier
from .audit import ROOT


@torch.inference_mode()
def continuous(chunks, front, model):
    """Reuse the last complete history across arbitrary block boundaries."""
    tail = np.empty(0, "f")
    t = 16384
    rows = []
    for x in chunks:
        raw = np.concatenate((tail, x))
        n = 1 + (len(raw) - 16384) // 2048
        if n <= 0:
            tail = raw
            continue
        for j in range(0, n, 128):
            count = min(n - j, 128)
            a = raw[2048 * j : 2048 * (j + count - 1) + 16384]
            if isinstance(model, Verifier):
                frames = frame_features(a, "mel")
                logits = torch.from_numpy(
                    model.scores(
                        np.stack([frames[i * 8 : i * 8 + 64] for i in range(count)])
                    )
                )
            elif not hasattr(model, "sequence"):
                windows = torch.from_numpy(a).unfold(0, 16384, 2048)
                logits = model(front(windows)[:, None])
            else:
                features = front(torch.from_numpy(a))[None, None]
                hidden = (
                    model.sequence(features)[-1][
                        0, :, model.frames - 1 :: 2048 // front.hop
                    ]
                    .mean(-1)
                    .T
                )
                logits = model.head(hidden)
            values = score(logits).tolist()
            assert len(values) == count
            rows.extend((t + i * 2048, z) for i, z in enumerate(values))
            t += count * 2048
        tail = raw[n * 2048 :].copy()
    return rows


def observe(
    data,
    role,
    cfg,
    front,
    model,
    minutes,
    policy=None,
    gate=None,
    twins=False,
    clip=False,
):
    for condition in cfg["conditions"] + cfg["profiles"]:
        negative = condition in cfg["profiles"]
        for removed in [False, True] if twins and not negative else [False]:
            words = []
            ledger = []

            def chunks():
                for x, twin, meta, work in scenes(
                    data, role, condition, minutes if negative else None
                ):
                    words.extend(meta)
                    ledger.append(work)
                    audio = twin if removed else x
                    yield pcm16(audio) if clip else audio

            if gate:
                d = Decoder(**policy)
                trace, counts = listen(chunks(), front, model, d, gate)
                scores = [(t, z) for t, _, _, _, _, z, _ in trace]
                extra = dict(
                    work=counts,
                    episodes=sum(r[2] for r in trace),
                    wakes=d.wakes,
                    cold=[r[0] for r in trace if r[2]],
                    suppressed=d.suppressed,
                )
            else:
                scores = continuous(chunks(), front, model)
                extra = {}
            yield (
                ("removed_" if removed else "") + condition,
                dict(
                    scores=scores,
                    words=words,
                    ledger=ledger,
                    ends=[w["end"] for w in words if w["go"]],
                    hours=len(ledger) / 60,
                    **extra,
                ),
            )


def grid(cfg, dev):
    yield dict(high=1e9)
    for ref in cfg["refractory_ticks"] if dev else cfg["refractory_ticks"][:1]:
        for low in cfg["low"]:
            for high in cfg["high"]:
                for medium in [None] + [v for v in cfg["medium"] if v < high]:
                    yield dict(high=high, medium=medium, low=low, refractory=ref)


def sweep(streams, cfg, role):
    if role not in ("dev", "cal"):
        raise ValueError("confirmation cannot tune")
    curve = []
    for policy in grid(cfg, role == "dev"):
        rates = []
        hits = []
        totals = []
        for key, trial in streams.items():
            wakes = rollout(trial["scores"], policy).wakes
            if key in cfg["profiles"]:
                rates.append(len(wakes) / trial["hours"])
            elif key in cfg["conditions"][:3]:
                hits.append(len(match(trial["ends"], wakes)))
                totals.append(len(trial["ends"]))
        assert len(rates) == 5 and len(hits) == 3
        worst = max(rates)
        floor = min(h / n for h, n in zip(hits, totals))
        pooled = sum(hits) / sum(totals)
        rank = (
            worst <= cfg["max_fah"],
            floor,
            pooled,
            -worst,
            policy.get("medium") is None,
        )
        curve.append(
            dict(policy=policy, hits=hits, totals=totals, rates=rates, rank=rank)
        )
    return max(curve, key=lambda r: r["rank"]), curve


def summarize(trials, policy, primary=False):
    results = {}
    for name, v in trials.items():
        d = rollout(v["scores"], policy) if "wakes" not in v else None
        wakes = d.wakes if d else v["wakes"]
        hits = match(v["ends"], wakes)
        delays = [(wakes[j] - v["ends"][i]) / 16 for i, j in hits.items()]
        target = [w for w in v["words"] if w["go"]]
        onsets = [(wakes[j] - target[i]["onset"]) / 16 for i, j in hits.items()]
        removed = name.startswith("removed_")
        count = 0 if removed else len(hits)
        false = len(wakes) - count
        hours = v["hours"]
        negatives = len(v["words"]) - len(target)
        results[name] = dict(
            hits=count,
            total=0 if removed else len(target),
            ids=sorted(hits),
            extras=false,
            misses=0 if removed else len(target) - count,
            events=wakes,
            exposure_h=hours,
            per_1000=1000 * false / negatives if negatives else None,
            rate=false / hours,
            upper95=chi2.ppf(0.95, 2 * (false + 1)) / 2 / hours,
            clusters=sum(
                i == 0 or t - wakes[i - 1] > 16000 for i, t in enumerate(wakes)
            ),
            delay_ms=np.percentile(delays, [50, 95]).tolist() if delays else [],
            onset_ms=np.percentile(onsets, [50, 95]).tolist() if onsets else [],
            shifted=[len(match(v["ends"], wakes, s)) for s in (-1280, 1280)],
            first=v["scores"][0][0] if v["scores"] else None,
            ticks=len(v["scores"]),
            counters=dict(d.stats if d else v["work"]),
            episodes=v.get("episodes", 1),
            placements=len(v["words"]),
            unique=len({w["path"] for w in v["words"]}),
            samples={k: sum(row[k] for row in v["ledger"]) for k in v["ledger"][0]},
        )
        if primary:
            from .diagnostics import causes, listener_cost

            starts = v.get("cold", [16384] if v["scores"] else [])
            results[name]["cost"] = listener_cost(
                v["scores"], starts, wakes, [] if removed else v["ends"], v.get("work")
            )
            if target and not removed:
                results[name]["waterfall"] = causes(
                    target,
                    v["scores"],
                    wakes,
                    hits,
                    policy,
                    d.suppressed if d else v["suppressed"],
                )
        if removed:
            results[name]["counterfactual_ids"] = results[name].pop("ids")
            results[name]["ids"] = []
    return results


def legacy(data, front, model, policy, gate):
    f = json.loads((ROOT / "m5/frozen.json").read_text())["config"]
    for cond in [*f["snrs"], "negative"]:
        stream = Benchmark(data, f, "test", str(cond))
        if gate:
            d = Decoder(**policy)
            trace, work = listen(stream, front, model, d, gate)
        else:
            d = rollout(continuous(stream, front, model), policy)
            work = d.stats
        hits, extras = old_match(stream.targets, d.wakes, f["matching"])
        yield (
            str(cond),
            dict(
                hits=len(hits),
                total=len(stream.targets),
                extras=len(extras),
                wakes=d.wakes,
                hours=stream.samples / 57600000,
                work=work,
            ),
        )


def paired(continuous_results, gated_results, conditions, source_words):
    """Speaker-block resampling keeps all conditions of the same speaker together."""
    rng = np.random.default_rng(7319)
    results = {}
    for name in conditions + ["pooled"]:
        group = conditions if name == "pooled" else [name]
        speakers = {}
        for key in group:
            a, b = set(continuous_results[key]["ids"]), set(gated_results[key]["ids"])
            for i, path in enumerate(source_words[key]):
                speaker = path.split("/")[-1].split("_nohash_")[0]
                speakers.setdefault(speaker, np.zeros(3))
                speakers[speaker] += (1, i in a, i in b)
        counts = np.stack(list(speakers.values()))
        draws = counts[rng.integers(len(counts), size=(2000, len(counts)))].sum(1)
        fp = draws[:, 1] / draws[:, 0]
        gated = draws[:, 2] / draws[:, 0]
        results[name] = dict(
            speakers=len(counts),
            continuous=np.quantile(fp, [0.025, 0.975]).tolist(),
            gated=np.quantile(gated, [0.025, 0.975]).tolist(),
            delta=np.quantile(gated - fp, [0.025, 0.975]).tolist(),
        )
        if name != "pooled":
            results[name].update(lost=sorted(a - b), gained=sorted(b - a))
    return results
