"""Phase 1.7b balanced event, cut, pair-ranking, and hard-negative objective."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.scenes import N

TIMES = np.arange(FIRST, N + 1, STEP)
CUT_CLASS = 35  # Unused slot in Wake.head (Linear(96, 36)); 0 deployed ASIC cost.


@dataclass
class Labels:
    events: np.ndarray          # (E, T) bool mask for full event [0, +256] ms pool
    rows: list                  # len E: stream index of each full event
    cut_rows: list              # len E: matched cut stream index or -1 if unpaired
    cut_windows: np.ndarray     # (E, T) bool mask for [e-128, e+512] ms around each end
    full_neg: np.ndarray        # (B, T) bool mask for full stream non-shoulder ticks
    early_shoulder: np.ndarray  # (B, T) bool mask for full stream [-128, 0) ms ticks
    group: np.ndarray           # (B,) int: 0=full, 1=cut, 2=comp, 3=ambient/silence
    auxiliary: list             # list of (row, tick, class_id)


def labels(batch, *, aux_cut_class=True):
    rows, cut_rows, events, cut_windows, aux = [], [], [], [], []
    full_neg = np.zeros((len(batch), len(TIMES)), bool)
    early_shoulder = np.zeros((len(batch), len(TIMES)), bool)
    group = np.zeros(len(batch), np.int64)

    # Map pair id -> cut stream index for exact full/cut pairing.
    cut_by_pair = {}
    for i, s in enumerate(batch):
        if s.scene == "cut" or getattr(s, "kind_group", None) == "cut":
            group[i] = 1
            if s.pair is not None and getattr(s, "pair_valid", True):
                cut_by_pair[s.pair] = i
        elif s.scene == "other":
            group[i] = 2
        elif s.scene in ("silence", "ambient"):
            group[i] = 3
        else:
            group[i] = 0

    for i, s in enumerate(batch):
        if s.auxiliary is not None:
            aux.append((i, *s.auxiliary))
            if aux_cut_class and group[i] == 0 and s.pair in cut_by_pair:
                c_idx = cut_by_pair[s.pair]
                tick = s.auxiliary[0]
                if 0 <= tick < len(TIMES):
                    aux.append((c_idx, tick, CUT_CLASS))
        if group[i] != 0 or not s.ends:
            continue
        ends = sorted(s.ends)
        delay = TIMES[None, :] - np.asarray(ends)[:, None]
        shoulder = (delay >= -STEP) & (delay <= 4 * STEP)
        full_neg[i] = ~shoulder.any(0)
        early_shoulder[i] = ((delay >= -STEP) & (delay < 0)).any(0)
        eligible = (delay >= 0) & (delay <= 2 * STEP)
        owner = np.where(eligible, delay, np.inf).argmin(0)
        c_idx = cut_by_pair.get(s.pair, -1) if getattr(s, "pair_valid", True) else -1
        for j, valid in enumerate(eligible):
            pool = valid & (owner == j)
            if not pool.any():
                raise ValueError("empty positive pool")
            events.append(pool)
            rows.append(i)
            cut_rows.append(c_idx)
            cut_windows.append(shoulder[j])

    T = len(TIMES)
    return Labels(
        events=np.array(events, bool).reshape(-1, T),
        rows=rows,
        cut_rows=cut_rows,
        cut_windows=np.array(cut_windows, bool).reshape(-1, T),
        full_neg=full_neg,
        early_shoulder=early_shoulder,
        group=group,
        auxiliary=aux,
    )


def _bce_pos(z, eps):
    return (1.0 - eps) * F.softplus(-z) + eps * F.softplus(z)


def _bce_neg(z, eps):
    return (1.0 - eps) * F.softplus(z) + eps * F.softplus(-z)


def _stream_mix(costs, mask, worst_frac):
    average = (costs * mask).sum(1) / mask.sum(1)
    worst = costs.masked_fill(~mask, -torch.inf).max(1).values
    return ((1.0 - worst_frac) * average + worst_frac * worst).mean()


def objective(logits, aux, y, loss_cfg, batch=None):
    """Balanced objective with explicit cut penalty, paired ranking, and top-k hard negs."""
    def t(x):
        return torch.as_tensor(x, device=logits.device)

    eps = float(loss_cfg.get("label_smoothing", 0.01))
    zero = logits.sum() * 0.0
    pos = cut_loss = pair_rank = comp_loss = comp_hard = full_neg = early_loss = amb_loss = ce = pos_hard = zero

    # 1. Positive full events: peak within [0, +256] ms
    full_peaks = None
    if y.rows:
        full_peaks = (
            logits[t(y.rows)]
            .masked_fill(~t(y.events), -torch.inf)
            .max(1)
            .values
        )
        pos_costs = _bce_pos(full_peaks, eps)
        pos = pos_costs.mean()
        pos_hw = float(loss_cfg.get("pos_hard_weight", 0.0))
        if pos_hw > 0.0:
            pk = min(int(loss_cfg.get("pos_hard_k", 4)), pos_costs.numel())
            pos_hard = torch.topk(pos_costs, pk).values.mean()

    grp = y.group
    cut_idx = np.flatnonzero(grp == 1)
    comp_idx = np.flatnonzero(grp == 2)
    amb_idx = np.flatnonzero(grp == 3)

    # 2. Cut streams (dedicated penalty, optional multiplier for continued speech cuts)
    if len(cut_idx):
        cut_z = logits[t(cut_idx)]
        cut_costs = _bce_neg(cut_z, eps)
        w_frac = float(loss_cfg.get("cut_worst_frac", 0.85))
        per_stream = (1.0 - w_frac) * cut_costs.mean(1) + w_frac * cut_costs.max(1).values
        speech_mult = float(loss_cfg.get("cut_speech_mult", 1.0))
        if batch is not None and speech_mult != 1.0:
            weights = torch.tensor(
                [speech_mult if batch[idx].context == "speech" else 1.0 for idx in cut_idx],
                device=logits.device,
                dtype=logits.dtype,
            )
            cut_loss = (per_stream * weights).sum() / weights.sum()
        else:
            cut_loss = per_stream.mean()

    # 3. Direct paired contrastive ranking: full_peak - cut_ref >= pair_margin (with optional logit caps)
    if full_peaks is not None and any(c >= 0 for c in y.cut_rows):
        keep_p = [k for k, c in enumerate(y.cut_rows) if c >= 0]
        p_full = full_peaks[t(keep_p)]
        c_rows = [y.cut_rows[k] for k in keep_p]
        c_wins = t(y.cut_windows[keep_p])
        c_z = logits[t(c_rows)]
        c_local = c_z.masked_fill(~c_wins, -torch.inf).max(1).values
        c_global = c_z.max(1).values
        alpha = float(loss_cfg.get("pair_local_frac", 0.5))
        c_ref = alpha * c_local + (1.0 - alpha) * c_global
        pos_cap = loss_cfg.get("pair_pos_cap")
        neg_cap = loss_cfg.get("pair_neg_cap")
        if pos_cap is not None:
            p_full = torch.clamp(p_full, max=float(pos_cap))
        if neg_cap is not None:
            c_ref = torch.clamp(c_ref, min=float(neg_cap))
        margin = float(loss_cfg.get("pair_margin", 6.0))
        pair_vals = F.softplus(margin - (p_full - c_ref))
        p_speech_mult = float(loss_cfg.get("pair_speech_mult", 1.0))
        if batch is not None and p_speech_mult != 1.0:
            pw = torch.tensor(
                [p_speech_mult if batch[r].context == "speech" else 1.0 for r in c_rows],
                device=logits.device,
                dtype=logits.dtype,
            )
            pair_rank = (pair_vals * pw).sum() / pw.sum()
        else:
            pair_rank = pair_vals.mean()

    # 4. Competitor speech streams + batch-level top-k hardest ticks
    if len(comp_idx):
        comp_z = logits[t(comp_idx)]
        comp_costs = _bce_neg(comp_z, eps)
        mask = torch.ones_like(comp_costs, dtype=torch.bool)
        comp_loss = _stream_mix(comp_costs, mask, float(loss_cfg.get("comp_worst_frac", 0.85)))
        k = min(int(loss_cfg.get("comp_hard_k", 8)), comp_costs.numel())
        comp_hard = torch.topk(comp_costs.reshape(-1), k).values.mean()

    # 5. Full-stream non-shoulder negatives (includes [-512, -128) premature region!)
    keep_fn = y.full_neg.any(1)
    if keep_fn.any():
        fn_mask = t(y.full_neg[keep_fn])
        fn_costs = _bce_neg(logits[t(np.flatnonzero(keep_fn))], eps)
        full_neg = _stream_mix(fn_costs, fn_mask, float(loss_cfg.get("full_neg_worst_frac", 0.75)))

    # 6. Optional mild pressure on early shoulder [-128, 0) ms
    early_w = float(loss_cfg.get("early_shoulder_weight", 0.0))
    if early_w > 0.0:
        keep_es = y.early_shoulder.any(1)
        if keep_es.any():
            es_mask = t(y.early_shoulder[keep_es])
            es_costs = _bce_neg(logits[t(np.flatnonzero(keep_es))], eps)
            early_loss = (es_costs * es_mask).sum() / es_mask.sum()

    # 7. Ambient / silence streams
    if len(amb_idx):
        amb_costs = _bce_neg(logits[t(amb_idx)], eps)
        amb_loss = amb_costs.mean()

    # 8. Auxiliary 36-class CE (class 35 supervises cut windows at 0 deployed cost!)
    if y.auxiliary:
        a_rows, a_ticks, a_targets = t(y.auxiliary).T
        ce = F.cross_entropy(aux[a_rows, a_ticks], a_targets)

    pos_hw = float(loss_cfg.get("pos_hard_weight", 0.0))
    total = (
        float(loss_cfg.get("pos_weight", 1.0)) * pos
        + pos_hw * pos_hard
        + float(loss_cfg.get("cut_weight", 2.0)) * cut_loss
        + float(loss_cfg.get("pair_rank_weight", 1.0)) * pair_rank
        + float(loss_cfg.get("comp_weight", 1.25)) * comp_loss
        + float(loss_cfg.get("comp_hard_weight", 0.75)) * comp_hard
        + float(loss_cfg.get("full_neg_weight", 0.75)) * full_neg
        + early_w * early_loss
        + float(loss_cfg.get("amb_weight", 0.25)) * amb_loss
        + float(loss_cfg.get("aux_weight", 0.35)) * ce
    )

    stats = {
        "loss": float(total.detach().item()),
        "pos": float(pos.detach().item()),
        "pos_hard": float(pos_hard.detach().item()),
        "cut": float(cut_loss.detach().item()),
        "pair_rank": float(pair_rank.detach().item()),
        "comp": float(comp_loss.detach().item()),
        "comp_hard": float(comp_hard.detach().item()),
        "full_neg": float(full_neg.detach().item()),
        "amb": float(amb_loss.detach().item()),
        "aux_ce": float(ce.detach().item()),
        "events": len(y.rows),
        "aux": len(y.auxiliary),
        "skipped_full_neg": int((grp == 0).sum() - keep_fn.sum()),
    }
    if full_peaks is not None:
        stats["peak_full_mean"] = float(full_peaks.detach().mean().item())
        stats["peak_full_min"] = float(full_peaks.detach().min().item())
    if len(cut_idx):
        cut_max = logits[t(cut_idx)].detach().max(1).values.cpu().numpy()
        stats["peak_cut_mean"] = float(cut_max.mean())
        if batch is not None:
            for ctx in ("silence", "noise", "speech"):
                vals = [cut_max[j] for j, idx in enumerate(cut_idx) if batch[idx].context == ctx]
                if vals:
                    stats[f"peak_cut_{ctx}"] = float(np.mean(vals))
    if len(comp_idx):
        stats["max_comp_mean"] = float(logits[t(comp_idx)].detach().max(1).values.mean().item())
    return total, stats
