"""Diagnostic service times for full development streams at fixed decisions."""

import gzip
import json
import numpy as np
from sentinel.p12.stream import Decoder, match
from .data import CFG, OUT, WORK, corpus, scene, save
from .gate import arm, features
from .model import load
from .timing import costs, service, latency


def schedule(z, live, policy):
    dec = Decoder(**policy)
    times, resets = [], []
    reset = True
    for k, natural in enumerate(live, 1):
        t = k * 256
        if not natural and t > dec.until:
            dec.sleep()
            reset = True
        elif k >= 64 and k % 8 == 0:
            times.append(t)
            resets.append(reset)
            dec.step(t, z[(k - 64) // 8], natural)
            reset = False
    return dec, times, resets


def delays(jobs, parallel, times, resets, wakes, ends):
    spans = [latency(j, parallel) for j in jobs]
    trace = service(times, resets, spans)
    by_t = {v["t"]: v for v in trace if "cycles" in v}
    delayed = [by_t[t]["interrupt"] for t in wakes if t in by_t]
    cycles = [v["cycles"] for v in by_t.values()]
    return dict(
        service=spans,
        interrupts=delayed,
        late=sum(v["late"] for v in by_t.values()),
        drops=len(trace) - len(by_t),
        max=max(cycles, default=0),
        p95=float(np.percentile(cycles, 95)) if cycles else 0,
        backlog=max((v["backlog"] for v in by_t.values()), default=0),
        hits=len(match(ends, delayed)) if len(trace) == len(by_t) else None,
    )


def run():
    dev = corpus(WORK)["dev"]
    for word in CFG["words"]:
        results = {}
        for c in CFG["conditions"] + CFG["profiles"]:
            chunks = scene(
                dev,
                word,
                "dev",
                c,
                CFG["dev_minutes"] if c in CFG["profiles"] else None,
            )
            f = features(x for x, *_ in chunks)
            schedules = {gate: arm(f, gate)[0] for gate in ["G4", "G4b_fixed"]}
            for name in ("reference", "corrected"):
                folder = OUT / (name + "_" + word)
                expected = json.loads((folder / "events.json").read_text())[c]
                p = json.loads((folder / "choice.json").read_text())["policy"]
                raw = json.loads(
                    gzip.decompress((folder / (c + ".json.gz")).read_bytes())
                )
                ends = [v["end"] for v in raw["placements"] if v["target"]]
                net, _ = load(name)
                jobs = costs(net)
                if net.completion is not None:
                    for job in jobs:
                        job["jobs"][-1] += net.completion.weight.numel() + 1
                result = results.setdefault(name, {})[c] = {}
                for gate, live in schedules.items():
                    d, times, resets = schedule(raw["scores"], live, p)
                    row = expected[gate]
                    assert (
                        d.wakes == row["wakes"]
                        and sorted(d.suppressed) == row["suppressed"]
                    )
                    assert (len(times), sum(resets)) == (
                        row["work"]["ticks"],
                        row["work"]["cold"],
                    )
                    result[gate] = {
                        k: delays(jobs, parallel, times, resets, d.wakes, ends)
                        for k, parallel in [("parallel", True), ("serial", False)]
                    }
            print(word, c, flush=True)
        save(OUT / ("interrupts_" + word + ".json"), results)
