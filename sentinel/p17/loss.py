"""Endpoint supervision. Every event gets one peak, every negative stream one worst tick."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .decode import FIRST, STEP
from .scenes import CFG, N

TIMES = np.arange(FIRST, N + 1, STEP)


@dataclass
class Labels:
    events: np.ndarray
    rows: list
    negative: np.ndarray
    auxiliary: list


def labels(batch):
    rows, events, aux = [], [], []
    negative = np.ones((len(batch), len(TIMES)), bool)
    for i, s in enumerate(batch):
        if s.auxiliary is not None:
            aux.append((i, *s.auxiliary))
        if not s.ends:
            continue
        delay = TIMES[None, :] - np.asarray(sorted(s.ends))[:, None]
        negative[i] = ~((delay >= -STEP) & (delay <= 4 * STEP)).any(0)
        eligible = (delay >= 0) & (delay <= 2 * STEP)
        owner = np.where(eligible, delay, np.inf).argmin(0)
        for j, valid in enumerate(eligible):
            pool = valid & (owner == j)
            if not pool.any():
                raise ValueError("empty positive pool")
            events.append(pool)
            rows.append(i)
    return Labels(np.array(events, bool).reshape(-1, len(TIMES)), rows, negative, aux)


def objective(logits, aux, y):
    def tensor(x):
        return torch.as_tensor(x, device=logits.device)

    zero = logits.sum() * 0
    pos = neg = ce = zero
    if y.rows:
        peaks = (
            logits[tensor(y.rows)]
            .masked_fill(~tensor(y.events), -torch.inf)
            .max(1)
            .values
        )
        pos = F.softplus(-peaks).mean()
    keep = y.negative.any(1)
    if keep.any():
        mask = tensor(y.negative[keep])
        costs = F.softplus(logits[tensor(np.flatnonzero(keep))])
        average = (costs * mask).sum(1) / mask.sum(1)
        worst = costs.masked_fill(~mask, -torch.inf).max(1).values
        neg = (average + worst).mean() * 0.5
    if y.auxiliary:
        rows, ticks, targets = tensor(y.auxiliary).T
        ce = F.cross_entropy(aux[rows, ticks], targets)
    loss = pos + neg + CFG["aux"] * ce
    return loss, {
        "skipped": int((~keep).sum()),
        "events": len(y.rows),
        "aux": len(y.auxiliary),
    }
