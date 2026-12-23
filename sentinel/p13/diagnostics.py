"""Diagnostics on known speech and the detector's source-independent clock."""

from collections import Counter
import numpy as np
import torch
import wave
from .data import OUT, WORK, CFG, VOCAB, bounds, encode, corpus, save, sources
from .model import load
from .evaluate import scores, odds


@torch.no_grad()
def clips(name):
    torch.set_num_threads(1)
    net, front = load(name)
    dev = corpus(WORK)["dev"]
    report = {}
    for word in CFG["words"]:
        yes, no = sources(dev, word)
        ledger = Counter()
        result = {}
        for age in [-4096, -1024, 0, 128, 2048, 4096]:
            views = []
            short = 0
            for path in yes:
                x = dev.read(path, 16000)
                a, b = bounds(x)
                stop = b + age
                end = min(stop, len(x))
                begin = max(0, stop - 16384)
                short += int(begin > a)
                raw = np.zeros(16384, "f")
                if end > begin:
                    raw[16384 + begin - stop : 16384 + end - stop] = x[begin:end]
                views.append(encode(raw, ledger, "clip"))
            h = net.sequence(front(torch.from_numpy(np.stack(views)))[:, None])[-1][
                :, :, -1
            ].mean(-1)
            z = odds(net, h, VOCAB.index(word))
            result[str(age)] = dict(
                n=len(yes),
                cropped_start=short,
                positive=int((z >= 0).sum()),
                top1=int((net.head(h).argmax(1) == VOCAB.index(word)).sum()),
                median=float(z.median()),
            )
        # Competitors scored without any target information during inference.
        per = {}
        for i in range(0, len(no), 128):
            batch = no[i : i + 128]
            views = []
            for path in batch:
                x = dev.read(path, 16000)
                stop = bounds(x)[1] + 2048
                raw = np.pad(x, (16384, 2048))[stop : stop + 16384]
                views.append(encode(raw, ledger, "negative"))
            h = net.sequence(front(torch.from_numpy(np.stack(views)))[:, None])[-1][
                :, :, -1
            ].mean(-1)
            for p, v in zip(batch, odds(net, h, VOCAB.index(word)).tolist()):
                per.setdefault(p.split("/")[0], []).append(v)
        report[word] = dict(
            endpoints=result,
            negative={
                k: dict(n=len(v), positive=sum(x >= 0 for x in v), max=max(v))
                for k, v in per.items()
            },
            ledger=ledger,
        )
    save(OUT / (name + "_clips.json"), report)


def coverage():
    result = {}
    parts = corpus(WORK)
    for role in ["train", "dev"]:
        part = parts[role]
        report = {}
        for word in VOCAB:
            paths = sources(part, word)[0]
            spans = []
            censored = 0
            shifts = []
            for path in paths:
                x = part.read(path, 16000)
                a, b = bounds(x)
                censored += int(a == 0 or b == 16000)
                spans.append(b - a)
                level = np.abs(x.reshape(-1, 160)).mean(1)
                alt = np.flatnonzero(level > max(0.001, 0.06 * level.max()))
                if len(alt):
                    shifts.append((alt[-1] + 1) * 10 - b // 16)
            report[word] = dict(
                n=len(paths),
                censored=censored,
                span_ms=np.percentile(spans, [50, 95, 100]).__truediv__(16).tolist(),
                late_crop_below90=sum(12288 < 0.9 * s for s in spans),
                shift_over80=sum(x > 80 for x in shifts),
            )
        result[role] = report
    save(OUT / "coverage.json", result)


@torch.no_grad()
def fragments(name, word):
    """Truncate each word 128 ms before its endpoint. No positive annotation."""
    from .score import decode
    import json

    folder = OUT / (name + "_" + word)
    policy = json.loads((folder / "choice.json").read_text())["policy"]
    net, front = load(name)
    part = corpus(WORK)["dev"]
    paths = sources(part, word)[0]
    ledger = Counter()
    ends = []

    def chunks():
        for i, path in enumerate(paths):
            x = part.read(path, 16000)
            start, end = bounds(x)
            cut = max(start, end - 2048)
            ends.append(48000 * i + 16000 + cut)
            x[cut:] = 0
            yield encode(np.pad(x, (16000, 16000)), ledger, "clipped_end")

    z = scores(chunks(), net, front, VOCAB.index(word))
    d = decode(z, policy)
    save(
        folder / "fragments.json",
        dict(n=len(paths), wakes=d.wakes, ends=ends, stats=ledger),
    )
