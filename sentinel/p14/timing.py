"""Software service model, not physical timing."""

import numpy as np
from sentinel.p13.timing import service
from .model import Residual, dependencies
from .core import OUT, CFG, save, match14


def jobs(net, cold, extra=False):
    deps = dependencies(net)
    need = [s if cold else s - {t - 8 for t in s} for s in deps]
    frames = len(need[0])
    work = [0] * frames
    macs = []
    skip = 0
    width = 32
    ring = 32 * len(deps[0])
    for i, b in enumerate(net.blocks, 1):
        width //= b.stride
        cost = b.conv.weight.numel() * width
        if not b.stem:
            cost += b.pw.weight.numel() * width
        residual = 0 if b.stem else b.conv.in_channels * width
        skip += residual * len(need[i])
        ring += (
            width
            * len(deps[i])
            * (b.conv.out_channels if b.stem else b.pw.out_channels)
        )
        macs.append(cost * len(need[i]))
        for s in need[i]:
            work[frames - 1 + s] += cost + residual
    mix = net.mix[0].weight.numel() + net.mix[4].weight.numel()
    for s in need[-1]:
        work[frames - 1 + s] += mix + 96 * (width + 1)
    head = net.head.weight.numel() + 96 * int(extra)
    work[-1] += head + 192 + 36 * 20 + 96 + int(extra) * 3
    return dict(
        frames=frames,
        counts=[len(s) for s in need[1:]],
        mac=sum(macs) + len(need[-1]) * mix + head,
        layer_mac=macs,
        skip=skip,
        jobs=work,
        live_values=ring + 96,
    )


def latency(job, parallel):
    fft = (1024 * 4 + 257 * 6) if parallel else 2304 * 4
    frame = 512 + fft + 257 * 3 + 489 + 32 * 8 + 64
    t = 0
    for i, n in enumerate(job["jobs"]):
        t = (max(t, (i + 1) * frame) if parallel else t + frame) + n
    reserve = 2048 * 7 + 8 * (126 + 48 * 3 + 24)
    return round(t * 1.15 / (1 - reserve / CFG["cycles"])) + (
        20000 if job["frames"] == 56 else 0
    )


def rescore(times, cold, wakes, ends, cycles):
    trace = service(times, cold, cycles)
    ok = [r for r in trace if "cycles" in r]
    lookup = set(wakes)
    delayed = [r["interrupt"] for r in ok if r["t"] in lookup]
    ids = match14(ends, delayed)
    return dict(
        drops=len(times) - len(ok),
        late=sum(r["late"] for r in ok),
        peak_depth=max((r["depth"] for r in ok), default=0),
        backlog=max((r["backlog"] for r in ok), default=0),
        max=max((r["cycles"] for r in ok), default=0),
        p95=float(np.percentile([r["cycles"] for r in ok], 95)) if ok else 0,
        interrupts=delayed,
        hits=len(ids),
        old_hits=len(match14(ends, delayed, 0)),
        lost=sorted(set(match14(ends, wakes)) - set(ids)),
    )


def report():
    net = Residual().eval()
    summary = {}
    for extra in (False, True):
        costs = [jobs(net, c, extra) for c in (True, False)]
        result = dict(costs=costs)
        for parallel in (False, True):
            cycles = [latency(j, parallel) for j in costs]
            results = {"cycles": cycles}
            for name, stride, interval in [
                ("steady", 1, 100),
                ("bursts", 1, 11),
                ("isolated", 20, 1),
                ("restart", 1, 1),
            ]:
                results[name] = rescore(
                    16384 + np.arange(100) * 2048 * stride,
                    [i % interval == 0 for i in range(100)],
                    [],
                    [],
                    cycles,
                )
            result["parallel" if parallel else "serial"] = results
        summary["two" if extra else "word"] = result
    save(OUT / "cycles.json", summary)
    print(
        [
            (
                k,
                [v["mac"] for v in r["costs"]],
                r["serial"]["cycles"],
                r["parallel"]["cycles"],
            )
            for k, r in summary.items()
        ]
    )
