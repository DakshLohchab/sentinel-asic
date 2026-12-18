import json, time
from collections import Counter
import torch
import numpy as np
from .network import CNN, Front, Cache, oracle, simulate, Round
from .stream import Decoder, listen, score, match


def timing(
    trace,
    work,
    products,
    parallel=False,
    queue=2,
    stall=0.15,
    power=20000,
    schedule=None,
):
    """FIFO snapshots at tick arrival. Drop newest on overflow, invalidate reuse."""
    finish = 0
    pending = []
    rows = []
    invalid = False
    for t, episode, cold, *_ in trace:
        arrival = t * 625
        pending = [p for p in pending if p > arrival]
        if len(pending) >= queue:
            rows.append(dict(t=t, drop=True))
            invalid = True
            continue
        cold = cold or invalid
        invalid = False
        n = 63 if cold else 8
        # Conservative complex transform, or packed 256-point plus reconstruction.
        fft = 2304 * 4 if not parallel else 1024 * 4 + 257 * 6
        dsp = n * (512 + fft + 257 * 3 + products + 32 * 8 + 64)
        net = work[int(not cold)] + 192 + 48
        # Serialize all CNN work for a frame, overlap only later DSP frames.
        cycles = dsp + net
        if parallel and schedule:
            by_frame = schedule[int(not cold)]
            assert len(by_frame) == n and sum(by_frame) + 288 == work[int(not cold)]
            cycles = 0
            for frame, macs in enumerate(by_frame, 1):
                cycles = max(cycles, frame * (dsp // n)) + macs
            cycles += 288 + 192 + 48
        start = max(arrival, finish)
        finish = start + round(cycles * (1 + stall)) + int(cold) * power
        pending.append(finish)
        rows.append(
            dict(
                t=t,
                interrupt=(finish + 624) // 625,
                cold=cold,
                cycles=finish - start,
                backlog=start - arrival,
                depth=len(pending),
                late=finish > arrival + 1280000,
            )
        )
    return rows


def parity(net, x, kind, start=0):
    cache = Cache(net, kind)
    seq = net.sequence(x)
    errors = np.zeros(7)
    steps = []
    for j in range(62, x.size(2), 8):
        window = x[:, :, j - 62 : j + 1]
        ref = net.sequence(window)
        y = net.head(ref[-1][:, :, -1].mean(-1))
        before = cache.mac
        z, layers = cache.update(
            window if j == 62 else x[:, :, j - 7 : j + 1], start + j
        )
        delta = []
        for a, b, c, ids in zip(layers, seq, ref, cache.ids):
            idx = [p - start for p in ids]
            delta.append((a - b[:, :, idx]).abs().max().item())
            torch.testing.assert_close(a, b[:, :, idx], atol=1e-4, rtol=0)
            torch.testing.assert_close(a[:, :, -1], c[:, :, -1], atol=1e-4, rtol=0)
        if j == 62 and kind == "selective":
            for a, b in zip(layers, oracle(net, window, start + j)):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
        delta.append((y - z).abs().max().item())
        torch.testing.assert_close(y, z, atol=1e-4, rtol=0)
        errors = np.maximum(errors, delta)
        steps.append((list(map(len, cache.ids)), cache.mac - before))
    assert all(v == steps[1] for v in steps[1:])
    return dict(
        errors=errors.tolist(),
        cold=steps[0],
        warm=steps[1],
        ring=sum(v.numel() for _, v in cache.rings.values()),
        reads=cache.reads,
        writes=cache.writes,
        peak_boundary=cache.peak,
        steps=len(steps),
    )


def profile(dest, seed=7319):
    torch.manual_seed(seed)
    net = CNN()
    front = Front()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    start = time.perf_counter()
    for i in range(5):
        x = torch.randn(100, 1, 63, 32)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x), torch.arange(100) % 3).backward()
        opt.step()
    train = (time.perf_counter() - start) / 5
    net.eval()
    q, scales = simulate(net, x)
    with torch.inference_mode():
        a = torch.randn(1, 1, 63 + 8 * 32, 32)
        start = time.perf_counter()
        for _ in range(10):
            net(x)
        report = dict(
            torch=str(torch.__version__),
            train_batch_s=train,
            infer_window_s=(time.perf_counter() - start) / 1000,
            params=sum(p.numel() for p in net.parameters()),
            kernels=sum(p.numel() for p in net.parameters() if p.ndim > 1),
            costs=net.costs(),
            active_bins=int(front.bank.any(0).sum()),
            products=int(front.bank.count_nonzero()),
        )
        for name in ["padded", "valid", "selective"]:
            report[name] = parity(net, a, name, 177)
        report["fake"] = parity(q, a, "selective", 177)
        report["fold_drift"] = (net(x) - net.folded()(x)).abs().max().item()
        report["ptq_drift"] = (score(net(x)) - score(q(x))).abs().max().item()
        report["activation"] = [
            (m.limit / 127, m.clipped, m.total)
            for m in q.modules()
            if isinstance(m, Round)
        ]
        (dest / "synthetic_scales.json").write_text(json.dumps(scales))
        traces = {}
        for scene, spans in dict(
            quiet=[],
            isolated=[(1, 1.3), (5, 5.3)],
            bursts=[(1, 1.4), (1.6, 2), (3, 3.4), (6, 6.5)],
            steady=[(0, 10)],
        ).items():
            sound = np.zeros(160000, "f")
            for lo, hi in spans:
                sound[int(lo * 16000) : int(hi * 16000)] = 0.08
            for gate in (None, (80, 32), (48, 16)):
                label = scene + str(gate)
                trace, counters = listen([sound], front, net, Decoder(3, 1), gate)
                lengths = list(Counter(r[1] for r in trace).values())
                data = dict(lengths=lengths, counters=counters, r4=len(trace) * 112928)
                assert counters["mac"] == sum(
                    report["selective"]["cold"][1]
                    + (n - 1) * report["selective"]["warm"][1]
                    for n in lengths
                )
                traces[label] = trace
                if gate == (80, 32) and trace:
                    # A probe wake at the first tick on or after each burst end.
                    ends = [int(hi * 16000) for _, hi in spans]
                    probes = match(ends, [r[0] for r in trace])
                    data["probe_hits"] = len(probes)
                    for kind in ("padded", "valid", "selective"):
                        for parallel in (False, True):
                            key = kind + str(parallel)
                            schedule = []
                            for window, size in [("cold", 63), ("warm", 8)]:
                                jobs = [0] * size
                                spaces = Cache(net, kind).spaces[1:]
                                for count, cost, stride in zip(
                                    report[kind][window][0], net.costs(), spaces
                                ):
                                    for index in range(count):
                                        jobs[-1 - index * stride] += cost
                                schedule.append(jobs)
                            rows = timing(
                                trace,
                                [report[kind][p][1] for p in ("cold", "warm")],
                                report["products"],
                                parallel,
                                schedule=schedule,
                            )
                            traces[label + key] = rows
                            times = [
                                rows[i]["interrupt"]
                                for i in sorted(probes.values())
                                if "interrupt" in rows[i]
                            ]
                            data[key] = dict(
                                missed=sum(r.get("late", True) for r in rows),
                                dropped=sum("drop" in r for r in rows),
                                max_backlog=max(r.get("backlog", 0) for r in rows),
                                initial_ms=rows[0]["cycles"] / 10000,
                                probe_hits=len(match(ends, times)),
                            )
                report[label] = data
    (dest / "synthetic_traces.json").write_text(json.dumps(traces))
    (dest / "synthetic.json").write_text(json.dumps(report, indent=2))
    print(report["selective"])
