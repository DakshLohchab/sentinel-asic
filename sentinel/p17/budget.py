"""Serial execution worksheet. No overlap credit between spectral and neural work."""

from math import ceil

from torch import nn

from sentinel.p14.model import Front, dependencies

from .decode import FIRST, STEP
from .scenes import CFG

CLOCK = CFG["clock"]
PERIOD = CLOCK * STEP // 16000
CPS = CLOCK // 16000


def service(indices, cold, worksheet):
    """Two jobs including service. Any drop invalidates cached history."""
    queue = []
    interrupts = []
    drops = late = backlog = 0
    stale = True
    for i, restart in zip(indices, cold, strict=True):
        arrival = (FIRST + i * STEP) * CPS
        queue = [t for t in queue if t > arrival]
        if len(queue) >= 2:
            drops += 1
            interrupts.append(None)
            stale = True
            continue
        start = queue[-1] if queue else arrival
        finish = start + worksheet["cold" if stale or restart else "warm"]["cycles"]
        queue.append(finish)
        interrupts.append((finish + CPS - 1) // CPS)
        late += int(finish - arrival > PERIOD)
        backlog = max(backlog, start - arrival)
        stale = False
    return {"interrupts": interrupts, "drops": drops, "late": late, "backlog": backlog}


def estimate(net):
    front = Front()
    graph = dependencies(net)
    training = sum(p.numel() for p in net.parameters())
    deployed = training - sum(p.numel() for p in net.head.parameters())
    if deployed != 31533 or PERIOD != CFG["cycles"]:
        raise ValueError("unbudgeted graph or clock")
    dim = net.head.in_features
    mix = sum(m.weight.numel() for m in net.mix if isinstance(m, nn.Linear))
    bins = front.bank.shape[1]
    nz = int(front.bank.count_nonzero())
    width = front.bank.shape[0]
    rows = [width]
    coeff = []
    skip = []
    result = []
    dense = 0
    frames = 184
    for b in net.blocks:
        width //= b.stride
        frames -= b.span
        row = width * (b.conv.out_channels if b.stem else b.pw.out_channels)
        rows.append(row)
        coeff.append(
            width * (b.conv.weight.numel() + (0 if b.stem else b.pw.weight.numel()))
        )
        skip.append(0 if b.stem else width * b.conv.in_channels)
        result.append(row + skip[-1])
        dense += frames * coeff[-1]
    ticks = (frames - 1) // 8
    aux = ticks * net.head.weight.numel()
    wake = net.wake.weight.numel()
    dense += frames * mix + ticks * wake + aux
    bn = sum(
        m.num_features
        for m in net.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
    )
    warm = [len(s - {j - 8 for j in s}) for s in graph]
    cold = list(map(len, graph))
    # Worst simultaneous old and new rows, even if a shorter lifetime is possible.
    slots = [(a + b) * r for a, b, r in zip(cold, warm, rows, strict=True)]
    storage = {
        "pcm": FIRST * 2,
        "parameters": 4 * deployed,
        "bn_statistics": 8 * bn,
        "sparse_cache": 4 * sum(slots),
        "embeddings": 8 * dim,
        "intermediate": 4 * (max(skip) + 2 * dim + max(rows)),
        "fft_complex": 8 * front.n,
        "power_mel": 4 * (bins + 32),
        "tables": 4 * (front.n + front.n + 2 * nz + 64),
        "gate_and_control": 2048,
    }
    # Single-port 32 KiB equivalents by independently addressed resource.
    banks = {
        "pcm": storage["pcm"],
        "weights": storage["parameters"] + storage["bn_statistics"],
        "activities": storage["sparse_cache"]
        + storage["embeddings"]
        + storage["intermediate"],
        "fft": storage["fft_complex"],
        "power": storage["power_mel"],
        "tables": storage["tables"],
        "gate": storage["gate_and_control"],
    }
    padded = {k: 32768 * ceil(v / 32768) for k, v in banks.items()}
    # FFT scratch uses two 32-bit words in lockstep per complex access.
    padded["fft"] = 2 * 32768
    data = {
        "deployed": deployed,
        "training": training,
        "dense_train_macs": dense,
        "dense_aux_macs": aux,
        "storage": storage,
        "bytes_total": sum(storage.values()),
        "bank_bytes": padded,
        "padded_bytes": sum(padded.values()),
        "area_three_mm2": 3 * 1520.16 * 618.30 / 1e6,
        "slots": slots,
        "mel_nonzero": nz,
        "bn_channels": bn,
    }
    for name, counts in (("cold", cold), ("warm", warm)):
        n = counts[0]
        layers = [c * v for c, v in zip(counts[1:], coeff, strict=True)]
        mac = sum(layers) + counts[-1] * mix + wake
        outputs = (
            sum(c * v for c, v in zip(counts[1:], result, strict=True))
            + 2 * dim * counts[-1]
        )
        residuals = (
            sum(c * v for c, v in zip(counts[1:], skip, strict=True)) + dim * counts[-1]
        )
        # Two reads + two writes per complex butterfly, plus drain per stage.
        spectral = n * (512 + 9 * (256 * 4 + 16) + 3 * bins + 2 * nz + 32 * 12 + 64)
        # MAC operand reads use separate banks. BN scale, offset, activation
        # and writeback serialized. Skip read and add each cost one cycle.
        neural = (
            mac + 4 * outputs + 2 * residuals + counts[-1] * dim * (width + 1) + 256
        )
        pcm_gate = STEP * 8 + 8 * (3 * 63 + 4 * 48 + 64)
        transfer = 2 * n * 32 + sum(
            c * r for c, r in zip(counts[1:], rows[1:], strict=True)
        )
        startup = 20000 if name == "cold" else 512
        stalls = ceil(0.08 * (spectral + neural + transfer))
        cycles = spectral + neural + pcm_gate + transfer + startup + stalls
        data[name] = {
            "counts": counts,
            "layer_macs": layers,
            "mac": mac,
            "spectral": spectral,
            "neural": neural,
            "pcm_gate": pcm_gate,
            "transfer": transfer,
            "startup": startup,
            "stalls": stalls,
            "cycles": cycles,
            "ms": cycles * 1000 / CLOCK,
            "slack": PERIOD - cycles,
        }
    return data


if __name__ == "__main__":
    import json

    from .model import Wake

    print(json.dumps(estimate(Wake()), indent=2))
