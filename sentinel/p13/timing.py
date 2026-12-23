"""Provisional two-entry FIFO, timings in cycles at ten MHz."""

import numpy as np
from sentinel.p12.network import Cache, dependencies, CNN
from .model import Reference
from .data import OUT, save


def costs(net):
    graph = dependencies(net, 0)
    spacing = Cache(net.eval()).spaces
    head = net.head.weight.numel()
    answer = []
    for cold, n in [(True, 63), (False, 8)]:
        jobs = [0] * n
        traffic = [0] * n
        for j, (ids, mac) in enumerate(zip(graph[1:], net.costs())):
            for i in ids:
                if i <= -n:
                    continue
                jobs[n - 1 + i] += mac
                # One weight read per MAC without local broadcast.
                traffic[n - 1 + i] += mac
        ring = sum(
            b.span // s * b.conv.in_channels * w
            for b, s, w in zip(net.blocks, spacing, [32, 16, 8, 4, 2, 2])
        )
        decoder = 240 if net.head.out_features == 3 else 36 * 20 + 96
        jobs[-1] += head + decoder
        traffic[-1] += head
        answer.append(
            dict(
                mac=sum(jobs) - decoder, jobs=jobs, ring=ring, weight_bytes=sum(traffic)
            )
        )
    return answer


def latency(job, parallel, detector=4):
    # Separate CNN and frontend SRAM banks, two operand reads plus output write.
    frame = (
        512
        + (1024 * 4 + 257 * 6 if parallel else 2304 * 4)
        + 257 * 3
        + 489
        + 32 * 8
        + 64
    )
    t = 0
    for i, mac in enumerate(job["jobs"]):
        t = max(t, (i + 1) * frame) + mac if parallel else t + frame + mac
    # Reserve raw PCM ring, level, filter and comparisons continuously.
    reserve = (2048 * (detector + 3) + 8 * (63 * 2 + 48 * 3 + 24)) / 1280000
    return round(t * 1.15 / (1 - reserve)) + (20000 if len(job["jobs"]) == 63 else 0)


def service(ticks, cold, cycles):
    queue = []
    finish = 0
    invalid = False
    rows = []
    for t, reset in zip(ticks, cold, strict=True):
        arrival = int(t) * 625
        queue = [v for v in queue if v > arrival]
        if len(queue) >= 2:
            invalid = True
            rows.append(dict(t=int(t), dropped=True))
            continue
        start = max(arrival, finish)
        finish = start + cycles[0 if reset or invalid else 1]
        queue.append(finish)
        invalid = False
        rows.append(
            dict(
                t=int(t),
                interrupt=(finish + 624) // 625,
                cycles=finish - arrival,
                backlog=start - arrival,
                depth=len(queue),
                late=finish - arrival > 1280000,
            )
        )
    return rows


def report():
    out = {}
    for name, net in [("p12", CNN()), ("reference", Reference())]:
        jobs = costs(net)
        data = {"jobs": jobs, "params": sum(p.numel() for p in net.parameters())}
        for parallel in [False, True]:
            cycles = [latency(v, parallel) for v in jobs]
            trials = {}
            for pattern, stride in [("steady", 1), ("isolated", 20), ("bursts", 1)]:
                t = 16384 + np.arange(100) * 2048 * stride
                reset = [
                    i == 0
                    or pattern == "isolated"
                    or (pattern == "bursts" and i % 11 == 0)
                    for i in range(len(t))
                ]
                r = service(t, reset, cycles)
                elapsed = [v["cycles"] for v in r if "cycles" in v]
                trials[pattern] = dict(
                    max=max(elapsed),
                    p95=float(np.percentile(elapsed, 95)),
                    late=sum(v.get("late", False) for v in r),
                    drops=len(t) - len(elapsed),
                    peak=max(v.get("depth", 0) for v in r),
                    backlog=max(v.get("backlog", 0) for v in r),
                )
            data["parallel" if parallel else "serial"] = dict(
                cycles=cycles, trials=trials
            )
        out[name] = data
    save(OUT / "cycles.json", out)
