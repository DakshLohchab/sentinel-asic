"""Fixed-model streaming diagnostics. Never consumes official test speech."""

from collections import Counter
import json
import numpy as np
import torch
from scipy.stats import chi2
from sentinel.p13.data import scene
from sentinel.p13.evaluate import interval
from .core import CFG, OUT, WORK, save, parts, match14, digest
from .model import Residual, Front
from .stream import collect, rollout, parity, search, isolated, write_trace
from .fragments import probes, fragment_rates
from .timing import rescore, latency, jobs
from .audit import split_causes
from .train import signature


def load(name):
    p = OUT / "best.pt"
    state = torch.load(p, map_location="cpu", weights_only=True)
    assert state["source"] == signature()
    net = Residual().eval()
    front = Front().eval()
    front.load_state_dict(state["front"])
    net.load_state_dict(state["net"])
    if name == "folded":
        from .precision import fold

        net = fold(net)
    elif name in ("ptq", "qat"):
        from .precision import build

        s = torch.load(OUT / (name + ".pt"), map_location="cpu", weights_only=True)
        assert s["parent"] == digest(p)
        net = build(net, [torch.ones(1, 1, 56, 32)])
        net.load_state_dict(s["net"])
        net.eval()
    elif name == "completion":
        net.completion = torch.nn.Linear(96, 1)
        head = torch.load(OUT / "completion.pt", weights_only=True, map_location="cpu")
        assert head["parent"] == digest(p)
        net.completion.load_state_dict(head["head"])
        net.eval()
    elif name != "word":
        raise ValueError(name)
    return net, front


def summarize(v, p, gated):
    d, w = rollout(v, p, gated)
    ends = v["ends"]
    ids = match14(ends, d.wakes)
    old = match14(ends, d.wakes, 0)
    extra = [t for j, t in enumerate(d.wakes) if j not in ids.values()]
    active = np.zeros(len(v["z"]), bool)
    active[w["indices"]] = True
    cutoff = p.get("medium", p["high"])
    completion = v["z"][:, 1] if "completion" in p else None
    detail = split_causes(
        ends,
        v["z"][:, 0],
        completion,
        cutoff,
        p.get("completion"),
        active,
        d.wakes,
        d.suppressed,
        voting="medium" in p,
    )
    assert len(detail) == len(ends)
    target = [r for r in v["rows"] if r["target"]]
    duplicate = sum(any(e - 2048 <= t <= e + 8192 for e in ends) for t in extra)
    premature = sum(
        any(r["onset"] <= t < r["end"] - 2048 for r in target)
        and not any(e - 2048 <= t <= e + 8192 for e in ends)
        for t in extra
    )
    delays = [(d.wakes[j] - ends[i]) / 16 for i, j in ids.items()]
    timing = {}
    if gated:
        net = Residual()
        for parallel in [False, True]:
            cycles = [
                latency(jobs(net, c, completion is not None), parallel)
                for c in [True, False]
            ]
            timing["parallel" if parallel else "serial"] = rescore(
                w["times"], w["cold"], d.wakes, ends, cycles
            )
    return dict(
        hours=v["hours"],
        hits=len(ids),
        total=len(ends),
        ids=sorted(ids),
        old_ids=sorted(old),
        wakes=d.wakes,
        extras=extra,
        premature=premature,
        duplicate=duplicate,
        suppressed=sorted(d.suppressed),
        delay_ms=np.percentile(delays, [50, 95]).tolist() if delays else [],
        interval=interval(v["rows"], ids) if ends else [],
        rate=len(extra) / v["hours"],
        upper95=chi2.ppf(0.95, 2 * (len(extra) + 1)) / 2 / v["hours"],
        counts=Counter(r["cause"] for r in detail),
        causes=detail,
        timing=timing,
        ticks=len(w["times"]),
        cold=sum(w["cold"]),
        forced=w["forced"],
        forced_frames=w["forced_frames"],
        duty=w["duty"],
        fft=w["fft"],
    ), active


def qualified(rows):
    checks = []
    for c in CFG["conditions"][:3]:
        a, b = rows[c]["continuous"], rows[c]["fixed"]
        n = a["total"]
        checks.extend(
            (
                min(a["hits"], b["hits"]) >= CFG["recall"] * n,
                (a["hits"] - b["hits"]) <= n * CFG["max_loss"],
            )
        )
    for c in CFG["profiles"]:
        checks.extend(
            rows[c][k]["rate"] <= CFG["max_fah"] for k in ("continuous", "fixed")
        )
    return all(checks)


def fragment_ok(result):
    return all(
        r["sources"] >= 100 and r["rate"] <= 0.01
        for k, r in result.items()
        if k.startswith(("aborted", "continued"))
    )


def evaluate(name, role="dev"):
    if role not in ("dev", "cal"):
        raise ValueError("no holdout access")
    part = parts()[role]
    net, front = load(name)
    folder = OUT / (name + "_" + role)
    folder.mkdir(exist_ok=True)
    streams = {}
    for c in CFG["conditions"] + CFG["profiles"]:
        v = collect(net, front, part, role, c, 60 if role == "dev" else 600)
        streams[c] = v
        print(name, role, c, len(v["z"]), flush=True)
    prior = (
        json.loads((OUT / "word_dev/summary.json").read_text())["choice"]["policy"]
        if name != "word" or role != "dev"
        else None
    )
    if role == "cal":
        dev = json.loads((OUT / (name + "_dev") / "summary.json").read_text())[
            "choice"
        ]["policy"]
        _, curve = search(streams, role, name == "completion")
        family = lambda p: p["high"] - p["medium"] if "medium" in p else None
        curve = [x for x in curve if family(x["policy"]) == family(dev)]
        point = max(curve, key=lambda r: r["rank"])
        prior = dev
    else:
        point, curve = search(streams, role, name == "completion")
    write_trace(folder / "curve.json.gz", curve)
    p = point["policy"]
    tests = {}
    for c in ["clean", "10", "W3"]:
        x = next(scene(part, "marvin", role, c, 1 if c == "W3" else None))[0]
        tests[c] = parity(net, front, x, p)
    rows = {}
    frozen = {}
    for c, v in streams.items():
        result = {}
        for key, g in [("continuous", False), ("fixed", True)]:
            result[key], active = summarize(v, p, g)
            if prior:
                frozen.setdefault(c, {})[key] = summarize(v, prior, g)[0]
        a, b = [set(result[k]["ids"]) for k in ["continuous", "fixed"]]
        result.update(lost=sorted(a - b), gained=sorted(b - a), ledger=v["ledger"])
        rows[c] = result
        write_trace(
            folder / (c + ".json.gz"),
            dict(
                placements=v["rows"],
                scores=v["z"].tolist(),
                active=np.flatnonzero(active).tolist(),
            ),
        )
    assert point["hits"] == [
        rows[c]["continuous"]["hits"] / len(streams[c]["ends"])
        for c in CFG["conditions"][:3]
    ]
    assert point["rates"] == [rows[c]["continuous"]["rate"] for c in CFG["profiles"]]
    if prior:
        write_trace(folder / "frozen.json.gz", dict(policy=prior, rows=frozen))
    save(folder / "events.json", rows)
    fragments = {}
    passes = True
    for w in ["marvin", "go"]:
        records, ledger = probes(net, front, part, w)
        report = dict(ledger=ledger)
        for arm, g in [("continuous", False), ("fixed", True)]:
            report[arm], trial = fragment_rates(records, p, g, True)
            write_trace(folder / (w + "_" + arm + ".json.gz"), trial)
            if w == "marvin":
                passes &= fragment_ok(report[arm])
        fragments[w] = report
    twins = {}
    for c in CFG["conditions"]:
        v = collect(net, front, part, role, c, removed=True)
        twins[c] = {
            arm: rollout(v, p, g)[0].wakes
            for arm, g in [("continuous", False), ("fixed", True)]
        }
    result = dict(
        choice=point,
        quality=qualified(rows),
        fragment_pass=passes,
        fragments=fragments,
        parity=tests,
        isolated=isolated(net, front, part),
        removed=twins,
        model_hash=digest(
            OUT / ("best.pt" if name in ["word", "folded"] else name + ".pt")
        ),
    )
    save(folder / "summary.json", result)
    print(name, role, point, result["quality"], passes, flush=True)
    return result
