"""Held-out saturation and integer diagnostics on actual candidate weights."""

import torch
from .core import parts, OUT, save
from .draw import Bank, Draw
from .model import word, Cache
from .precision import Grid, integer
from .evaluate import load


@torch.inference_mode()
def precision():
    bank = Bank(parts()["dev"])
    x, y = Draw(7031).batch(bank)
    net, front = load("word")
    mel = front(x)[:, None]
    ref = net(mel)
    report = {}
    for name in ["folded", "ptq", "qat"]:
        q, _ = load(name)
        for m in q.modules():
            if isinstance(m, Grid):
                m.count = True
        z = q(mel)
        row = dict(
            logit=float((ref - z).abs().max()),
            score=float((word(ref) - word(z)).abs().max()),
        )
        if name != "folded":
            row["saturation"] = {
                k: m.stats.tolist() for k, m in q.named_modules() if isinstance(m, Grid)
            }
            zi, acc = integer(q, mel[:16])
            row.update(
                integer_max=float((zi - z[:16]).abs().max()),
                integer_score=float((word(zi) - word(z[:16])).abs().max()),
                accumulators=acc,
            )
        cache = Cache(q)
        errors = []
        seq = torch.cat([mel[:1], mel[1:2, :, :16]], 2)
        for j in [55, 63, 71]:
            y, _ = cache.step(
                seq[:, :, 0:56] if j == 55 else seq[:, :, j - 7 : j + 1], j
            )
            errors.append(float((y - q(seq[:, :, j - 55 : j + 1])).abs().max()))
        row["cache"] = errors
        report[name] = row
    save(OUT / "precision.json", report)
