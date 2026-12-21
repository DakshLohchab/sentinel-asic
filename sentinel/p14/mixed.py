"""Historical ten-hour mixed W0 at each saved development operating point."""

import json
import numpy as np
from collections import Counter
from sentinel.p13.gate import tapes, noise_chunks, levels, arm
from sentinel.p13.data import encode
from .core import OUT, parts, save
from .stream import scores, rollout, write_trace
from .evaluate import load
from .timing import jobs, latency, rescore


def run(name):
    net, front = load(name)
    data = parts()
    p = json.loads((OUT / (name + "_dev") / "summary.json").read_text())["choice"][
        "policy"
    ]
    f = []
    ledger = Counter()

    def chunks():
        state = (0.0, 0.0, 0.0, 0, 0)
        for x in noise_chunks(data, tapes(data), "W0", 600):
            raw = encode(x, ledger, "mixed")
            g, state = levels(raw.astype(float), state)
            f.append(g)
            yield raw

    z = scores(net, front, chunks())
    live = arm(np.concatenate(f, 1), "G4b_fixed")[0]
    assert len(z) == 281243 and live.sum() == 643940
    v = dict(z=z, live=live)
    results = {"ledger": ledger, "policy": p}
    for key, gated in [("continuous", False), ("fixed", True)]:
        d, work = rollout(v, p, gated)
        n = sum(work["cold"])
        t = len(work["times"])
        costs = [jobs(net, b, net.completion is not None) for b in [True, False]]
        timing = {}
        for parallel in (True, False):
            cycles = [latency(u, parallel) for u in costs]
            timing["parallel" if parallel else "serial"] = rescore(
                work["times"], work["cold"], d.wakes, [], cycles
            )
        results[key] = dict(
            wakes=d.wakes,
            ticks=t,
            cold=n,
            forced=work["forced"],
            forced_frames=work["forced_frames"],
            fft=work["fft"],
            duty=work["duty"],
            mac=costs[0]["mac"] * n + costs[1]["mac"] * (t - n),
            timing=timing,
        )
    results["savings"] = {
        k: 1 - results["fixed"][k] / results["continuous"][k] for k in ["fft", "mac"]
    }
    results["matched_fft_saving"] = 0.0
    save(OUT / (name + "_mixed.json"), results)
    write_trace(
        OUT / (name + "_mixed.json.gz"), dict(scores=z.tolist(), active=work["indices"])
    )
