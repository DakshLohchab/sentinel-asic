"""Phase 1.8 Stage 1 recognition-first objective (ZERO cut / pair-ranking losses).

Explicitly separates learning MARVIN acoustic identity and unrelated-word
rejection from later incomplete-word rejection. Uses clean 35-class auxiliary CE
(no CUT_CLASS pollution, no fabricated linear phoneme labels).
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.scenes import N

TIMES = np.arange(FIRST, N + 1, STEP)


@dataclass
class LabelsP18:
    events: np.ndarray        # (E, T) bool mask for [0, +256] ms positive peak pool
    rows: list                # stream index of each target event
    negative: np.ndarray      # (B, T) bool mask for non-shoulder negative ticks
    group: np.ndarray         # (B,) int: 0=pos, 1=comp, 2=amb
    auxiliary: list           # (row, tick, class_id) in 0..34


def labels_p18(batch):
    rows, events, aux = [], [], []
    negative = np.ones((len(batch), len(TIMES)), bool)
    group = np.zeros(len(batch), np.int64)
    for i, s in enumerate(batch):
        group[i] = 0 if s.group == "pos" else (1 if s.group == "comp" else 2)
        if s.auxiliary is not None:
            tick, cls_id = s.auxiliary
            if 0 <= tick < len(TIMES) and 0 <= cls_id < 35:
                aux.append((i, tick, cls_id))
        if not s.ends:
            continue
        delay = TIMES[None, :] - np.asarray(sorted(s.ends))[:, None]
        # Exclude shoulders [-128, +512] ms from negative penalty so fast/slow endings aren't punished.
        negative[i] = ~((delay >= -STEP) & (delay <= 4 * STEP)).any(0)
        eligible = (delay >= 0) & (delay <= 2 * STEP)
        owner = np.where(eligible, delay, np.inf).argmin(0)
        for j, valid in enumerate(eligible):
            pool = valid & (owner == j)
            if not pool.any():
                raise ValueError("empty positive pool")
            events.append(pool)
            rows.append(i)
    return LabelsP18(
        events=np.array(events, bool).reshape(-1, len(TIMES)),
        rows=rows,
        negative=negative,
        group=group,
        auxiliary=aux,
    )


def _bce_pos(z, eps):
    return (1.0 - eps) * F.softplus(-z) + eps * F.softplus(z)


def _bce_neg(z, eps):
    return (1.0 - eps) * F.softplus(z) + eps * F.softplus(-z)


def objective_stage1(logits, aux, y: LabelsP18, loss_cfg: dict):
    """Stage 1 pure recognition objective: zero fragment loss, zero pair-ranking loss."""
    if float(loss_cfg.get("cut_weight", 0.0)) != 0.0 or float(loss_cfg.get("pair_rank_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 forbids cut and pair-ranking losses")

    def t(x):
        return torch.as_tensor(x, device=logits.device)

    eps = float(loss_cfg.get("label_smoothing", 0.005))
    zero = logits.sum() * 0.0
    pos = comp = comp_hard = full_neg = amb = ce = zero

    full_peaks = None
    if y.rows:
        full_peaks = logits[t(y.rows)].masked_fill(~t(y.events), -torch.inf).max(1).values
        pos = _bce_pos(full_peaks, eps).mean()

    comp_idx = np.flatnonzero(y.group == 1)
    if len(comp_idx):
        c_costs = _bce_neg(logits[t(comp_idx)], eps)
        w_frac = float(loss_cfg.get("comp_worst_frac", 0.70))
        comp = ((1.0 - w_frac) * c_costs.mean(1) + w_frac * c_costs.max(1).values).mean()
        k = min(int(loss_cfg.get("comp_hard_k", 12)), c_costs.numel())
        comp_hard = torch.topk(c_costs.reshape(-1), k).values.mean()

    pos_neg_mask = y.negative & (y.group[:, None] == 0)
    keep_fn = pos_neg_mask.any(1)
    if keep_fn.any():
        m = t(pos_neg_mask[keep_fn])
        fn_costs = _bce_neg(logits[t(np.flatnonzero(keep_fn))], eps)
        avg = (fn_costs * m).sum(1) / m.sum(1)
        worst = fn_costs.masked_fill(~m, -torch.inf).max(1).values
        full_neg = (0.5 * avg + 0.5 * worst).mean()

    amb_idx = np.flatnonzero(y.group == 2)
    if len(amb_idx):
        amb = _bce_neg(logits[t(amb_idx)], eps).mean()

    if y.auxiliary:
        a_rows, a_ticks, a_targets = t(y.auxiliary).T
        ce = F.cross_entropy(aux[a_rows, a_ticks], a_targets)

    total = (
        float(loss_cfg.get("pos_weight", 1.5)) * pos
        + float(loss_cfg.get("comp_weight", 1.0)) * comp
        + float(loss_cfg.get("comp_hard_weight", 0.6)) * comp_hard
        + float(loss_cfg.get("full_neg_weight", 0.5)) * full_neg
        + float(loss_cfg.get("amb_weight", 0.25)) * amb
        + float(loss_cfg.get("aux_weight", 0.35)) * ce
    )
    stats = {
        "loss": float(total.detach().item()),
        "pos": float(pos.detach().item()),
        "comp": float(comp.detach().item()),
        "comp_hard": float(comp_hard.detach().item()),
        "full_neg": float(full_neg.detach().item()),
        "amb": float(amb.detach().item()),
        "aux_ce": float(ce.detach().item()),
        "events": len(y.rows),
        "aux": len(y.auxiliary),
    }
    if full_peaks is not None:
        stats["peak_full_mean"] = float(full_peaks.detach().mean().item())
        stats["peak_full_min"] = float(full_peaks.detach().min().item())
    if len(comp_idx):
        stats["max_comp_mean"] = float(logits[t(comp_idx)].detach().max(1).values.mean().item())
    return total, stats
