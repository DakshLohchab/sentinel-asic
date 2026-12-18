"""Offline regression only. Never selects a new cutoff."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sentinel.p11.bench import match
from sentinel.p11.scoring import suppress
from sentinel.download import digest

ROOT = Path("results/phase1_1/full")


def bound(starts, ticks, gap=0, pair=False, lo=3200, hi=31200):
    # Equal-width intervals in start order. Exchange the first assignment
    # for the earliest eligible tick. All later assignments remain feasible.
    ticks = np.asarray(ticks)
    if pair:
        ticks = ticks[1:][np.diff(ticks) <= 6144]
    last = -(10**12)
    count = 0
    for s in starts:
        i = ticks.searchsorted(max(s + lo, last + max(1, gap)))
        if i < len(ticks) and ticks[i] <= s + hi:
            last = ticks[i]
            count += 1
    return count


def audit(dest):
    f = json.loads((ROOT / "m5/frozen.json").read_text())
    cfg = f["config"]
    frozen = f["operating"]["7319"]
    rows = pd.read_csv(ROOT / "m4/comparisons.csv")
    strict = rows.query(
        "seed==7319 and point=='constrained' and cooldown and not confirmation and rule=='odds' and margin==0.75"
    ).iloc[0]
    metrics = pd.read_csv(ROOT / "m6/metrics.csv").query("policy=='full_7319'")
    parts = json.loads((ROOT / "partitions.json").read_text())
    assert digest(ROOT / "partitions.json") == f["partitions_sha"]
    assert (parts["train"]["go"], parts["train"]["other"]) == (3106, 81737)
    report = dict(
        partitions=parts,
        negative_sources=json.loads((ROOT / "m6/sources.json").read_text()),
    )
    report["unmined_reconstruction"] = draws(parts, cfg)
    logs = []
    pairs = []
    for m in metrics.itertuples():
        name = ("removed_" if m.removed else "") + m.condition
        data = pd.read_csv(
            ROOT / f"m6/{name}_full.csv.gz", float_precision="round_trip"
        )
        ann = pd.read_csv(ROOT / f"m6/{name}_annotations.csv.gz")
        w = ann[ann.go].reset_index(drop=True)
        if name == "negative":
            assert len(ann) == 22200
            report["negative_words"] = (
                ann.path.str.split("/").str[0].value_counts().to_dict()
            )
            assert (
                len(ann) - ann.path.nunique() == report["negative_sources"]["repeats"]
            )
        t = data.end.values
        slots = data[["trigger", "end"]].values
        passing = (data.score >= frozen["threshold"]) & (
            data.margin >= frozen["margin"]
        )
        assert np.allclose(data.p_go, 1 / (1 + np.exp(-data.score)), atol=1e-12)
        info = dict(
            calls=len(t),
            dropped=m.dropped,
            retries=m.retry,
            fft=m.fft,
            macs=m.classifier_macs,
            bounds=[bound(w.start, t, g, p) for g in (0, 20480) for p in (False, True)],
        )
        ticks = np.arange(16384, m.samples + 1, 2048)
        info["rolling_end_bounds"] = [
            bound(sorted(w.end), ticks, g, False, 0, 8192) for g in (4096, 6144, 20480)
        ]
        truth = list(w.itertuples())
        for key, pos, confirm in [
            ("pair", passing, True),
            ("single", passing, False),
            (
                "strict",
                (data.score >= strict.threshold) & (data.margin >= strict.margin),
                False,
            ),
            ("prob", data.p_go >= 0.41, False),
        ]:
            ids, sup = suppress(slots, pos, cfg, confirm)
            hits, extras = match(truth, t[ids], cfg["matching"])
            if key == "pair":
                assert np.array_equal(ids, np.flatnonzero(data.decision == "wake"))
                assert (
                    all(data.word_index.iloc[ids[j]] == i for i, j in hits.items())
                    if not m.removed
                    else True
                )
                pairs.extend(
                    (m.condition, i, int(row.start), m.removed, i in hits)
                    for i, row in enumerate(truth)
                )
                positive = np.flatnonzero(pos)
                if not m.removed:
                    info["waterfall"] = waterfall(w, data, ids, pos, hits)

                def visible(i):
                    return set(w.index[(w.onset < t[i]) & (w.end > t[i] - 16384)])

                both = (
                    [
                        (visible(positive[positive.searchsorted(i) - 1]), visible(i))
                        for i in ids
                    ]
                    if truth
                    else []
                )
                info["different_visible_words"] = sum(
                    bool(a and b and not a & b) for a, b in both
                )
                info["retry_hits"] = sum(
                    data.state.iloc[ids[j]] == "retry" for j in hits.values()
                )
                active = slots[data.state == "active"]
                primary, _ = suppress(
                    active, pos[data.state == "active"].values, cfg, True
                )
                info["retry_only"] = len(
                    hits.keys()
                    - match(truth, active[primary, 1], cfg["matching"])[0].keys()
                )
                info["visible90"] = sum(
                    any(
                        min(end, r.end) - max(end - 16384, r.onset)
                        >= 0.9 * (r.end - r.onset)
                        for end in t[(t >= r.start + 3200) & (t <= r.start + 31200)]
                    )
                    for r in truth
                )
            info[key] = dict(
                hits=0 if m.removed else len(hits),
                extras=len(ids) if m.removed else len(extras),
                suppressed=sup,
                passes=int(pos.sum()),
            )
            if name == "negative":
                info[key]["upper95_h"] = (
                    chi2.ppf(0.95, 2 * (len(ids) + 1)) / 2 / m.hours
                )
            inverse = {j: i for i, j in hits.items()}
            logs.extend(
                (name, key, int(t[idx]), inverse.get(j, -1), data.state.iloc[idx])
                for j, idx in enumerate(ids)
            )
        report[name] = info
    table = pd.DataFrame(
        pairs, columns=["condition", "id", "start", "removed", "hit"]
    ).pivot(index=["condition", "id", "start"], columns="removed", values="hit")
    assert not table.isna().any().any()
    report["paired_counts"] = {str(k): int(v) for k, v in table.value_counts().items()}
    table.to_csv(dest / "twins.csv.gz", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(
        logs,
        columns=["timeline", "rule", "sample", "insertion_or_counterfactual", "state"],
    ).to_csv(
        dest / "events.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    targets = [report[str(k)] for k in cfg["snrs"]]
    report["bounds"] = np.sum([v["bounds"] for v in targets], 0).tolist()
    report["totals"] = {
        k: [sum(v[k]["hits"] for v in targets), report["negative"][k]["extras"]]
        for k in ["pair", "single", "strict", "prob"]
    }
    (dest / "audit.json").write_text(json.dumps(report, indent=2, default=int))
    print(report["bounds"], report["totals"])


def draws(parts, cfg):
    """Replicate the *unmined* epoch index stream, no training or waveform reads."""
    import torch
    from sentinel.p11.models import network

    spec = cfg["training"]
    counts = [
        parts["train"]["go"] * spec["go_views"],
        spec["others"],
        spec["background"],
    ]
    labels = np.repeat(np.arange(3), counts)
    weights = torch.as_tensor(1.0 / np.bincount(labels)[labels], dtype=torch.float32)
    with torch.random.fork_rng():
        torch.manual_seed(cfg["seed"])
        network("R4")
        draws = torch.cat(
            [
                torch.multinomial(
                    weights, spec["steps_per_epoch"] * spec["batch"], replacement=True
                )
                for _ in range(spec["epochs"])
            ]
        ).numpy()
    unique = np.unique(draws)
    return dict(
        draws=np.bincount(labels[draws]).tolist(),
        views=np.bincount(labels[unique]).tolist(),
        go_paths=len(set(unique[labels[unique] == 0] % parts["train"]["go"])),
    )


def waterfall(w, data, ids, positive, hits):
    from collections import Counter

    stages = Counter()
    t = data.end.to_numpy()
    passing = t[positive]
    confirmed = passing[1:][np.diff(passing) <= 6144]
    for i, r in enumerate(w.itertuples()):
        if i in hits:
            stages["wake"] += 1
            continue

        def valid(x):
            return x[(x >= r.start + 3200) & (x <= r.start + 31200)]

        slots = valid(t)
        if not len(slots):
            reason = "no_tick"
        elif not np.any((slots > r.onset) & (slots - 16384 < r.end)):
            reason = "no_overlap"
        elif not len(valid(passing)):
            reason = "score"
        elif not len(valid(confirmed)):
            reason = "confirmation"
        elif not len(valid(t[ids])):
            reason = "cooldown"
        else:
            reason = "assignment"
        stages[reason] += 1
    assert stages.total() == len(w)
    return dict(stages)
