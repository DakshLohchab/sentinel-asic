"""Phase 1.8 Stage 1 v3: peak-unleashed BCWake + streaming-calibrated 36-class aux head.

Fixes the two verified Stage 1 v2 regressions and the aux_killer_test root cause:
1. spike_weight = 0.0 (removes the 8-20% quadratic gradient drag that compressed positive peaks).
2. Milder overlap_sir_range_db = [-3.0, 12.0] and speed_range = [0.95, 1.05] to protect 4-tap phase alignment.
3. Instantiates BCWake(..., n_classes=36) where class 35 = __nonword__ (NOT cut!).
   Supervises aux on unobstructed words (0..34) PLUS streaming negative ticks (comp, full_neg, amb)
   toward class 35, PLUS event-level aux margin BCE on z_aux = aux_marvin - logsumexp(aux_others).

Strictly forbids cut_weight != 0 and pair_rank_weight != 0. Zero edits to existing p18 modules.
"""

import copy
import json
import random
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sentinel.download import digest
from sentinel.p14.core import TARGET
from sentinel.p17b.train import freq_mask, update_ema

from .arch import BCWake
from .budget import estimate_p18
from .evaluate import review_p18
from .recog_max import (
    DrawP18V2,
    LabelsV2,
    _bce_neg,
    _bce_pos,
    labels_recog_max,
    load_frozen_front_v2,
    lr_at_v2,
)

NONWORD_CLASS = 35
N_CLASSES_V3 = 36


def build_p18_v3_net(cfg: dict) -> BCWake:
    acfg = cfg["arch"]
    stages = [tuple(s) for s in acfg["stages"]]
    n_classes = int(acfg.get("n_classes", N_CLASSES_V3))
    if n_classes != N_CLASSES_V3:
        raise ValueError(f"Stage 1 v3 expects n_classes={N_CLASSES_V3}, got {n_classes}")
    return BCWake(
        stem_channels=acfg.get("stem_channels", 8),
        stem_t_stride=acfg.get("stem_t_stride", 2),
        stages=stages,
        taps=tuple(acfg.get("taps", (12, 8, 4, 0))),
        head_hidden=acfg.get("head_hidden", 24),
        n_classes=n_classes,
        dropout=acfg.get("dropout", 0.05),
    )


def aux_margins(aux_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (aux_lse_margin, aux_max_margin) along last dimension for TARGET vs all others."""
    n_cls = aux_logits.shape[-1]
    idx = [i for i in range(n_cls) if i != TARGET]
    z_marv = aux_logits[..., TARGET]
    z_oth = aux_logits[..., idx]
    return z_marv - torch.logsumexp(z_oth, dim=-1), z_marv - z_oth.max(dim=-1).values


def objective_recog_v3(
    logits: torch.Tensor,
    aux: torch.Tensor,
    y: LabelsV2,
    loss_cfg: dict,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Peak-unleashed wake loss + streaming-negative-calibrated 36-class aux loss.

    Strictly forbids cut and pair-ranking losses.
    """
    if float(loss_cfg.get("cut_weight", 0.0)) != 0.0 or float(loss_cfg.get("pair_rank_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v3 forbids cut and pair-ranking losses")
    if float(loss_cfg.get("spike_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v3 disables spike_weight (must be 0.0)")

    def t(x):
        return torch.as_tensor(x, device=logits.device)

    eps = float(loss_cfg.get("label_smoothing", 0.005))
    zero = logits.sum() * 0.0
    pos = comp = comp_hard = full_neg = amb = zero
    aux_ce = aux_neg_ce = aux_margin_loss = zero

    # --- Deployed binary wake head losses (peak-unleashed, zero spike drag) ---
    full_peaks = None
    if y.rows:
        rows_t = t(y.rows)
        ev_t = t(y.events)
        full_peaks = logits[rows_t].masked_fill(~ev_t, -torch.inf).max(1).values
        pos = _bce_pos(full_peaks, eps).mean()

    comp_idx = np.flatnonzero(y.group == 1)
    if len(comp_idx):
        comp_z = logits[t(comp_idx)]
        c_costs = _bce_neg(comp_z, eps)
        w_frac = float(loss_cfg.get("comp_worst_frac", 0.70))
        comp = ((1.0 - w_frac) * c_costs.mean(1) + w_frac * c_costs.max(1).values).mean()
        k = min(int(loss_cfg.get("comp_hard_k", 16)), c_costs.numel())
        comp_hard = torch.topk(c_costs.reshape(-1), k).values.mean()

    pos_neg_mask = y.negative & (y.group[:, None] == 0)
    keep_fn = pos_neg_mask.any(1)
    if keep_fn.any():
        m = t(pos_neg_mask[keep_fn])
        fn_z = logits[t(np.flatnonzero(keep_fn))]
        fn_costs = _bce_neg(fn_z, eps)
        avg = (fn_costs * m).sum(1) / m.sum(1)
        worst = fn_costs.masked_fill(~m, -torch.inf).max(1).values
        full_neg = (0.5 * avg + 0.5 * worst).mean()

    amb_idx = np.flatnonzero(y.group == 2)
    if len(amb_idx):
        amb = _bce_neg(logits[t(amb_idx)], eps).mean()

    # --- Streaming-calibrated 36-class auxiliary head ---
    if y.auxiliary:
        a_rows, a_ticks, a_targets = t(y.auxiliary).T
        aux_ce = F.cross_entropy(aux[a_rows, a_ticks], a_targets)

    aux_lse, aux_max = aux_margins(aux)
    # Streaming negative ticks for aux -> NONWORD_CLASS (35): k_rand random + 1 hardest per stream.
    n_rand = int(loss_cfg.get("aux_neg_rand_ticks", 4))
    neg_rows, neg_ticks = [], []
    aux_neg_mask = np.zeros_like(y.negative, dtype=bool)
    if len(comp_idx):
        aux_neg_mask[comp_idx] = True
    if keep_fn.any():
        aux_neg_mask |= pos_neg_mask
    if len(amb_idx):
        aux_neg_mask[amb_idx] = True
    # Exclude clean aux word ticks from being labeled as __nonword__.
    for r, tk, _ in y.auxiliary:
        aux_neg_mask[r, tk] = False

    if aux_neg_mask.any():
        aux_lse_det = aux_lse.detach()
        mask_t = t(aux_neg_mask)
        hardest_vals = aux_lse_det.masked_fill(~mask_t, -torch.inf)
        for r in range(aux.shape[0]):
            valid = np.flatnonzero(aux_neg_mask[r])
            if not len(valid):
                continue
            hard_tk = int(hardest_vals[r].argmax().item())
            chosen = {hard_tk}
            if n_rand > 0 and len(valid) > 1:
                if rng is not None:
                    picks = rng.choice(valid, size=min(n_rand, len(valid)), replace=False)
                else:
                    picks = valid[: min(n_rand, len(valid))]
                chosen.update(int(p) for p in picks)
            for tk in chosen:
                neg_rows.append(r)
                neg_ticks.append(tk)
    if neg_rows:
        nr_t = t(neg_rows)
        nt_t = t(neg_ticks)
        tgt_nw = torch.full((len(neg_rows),), NONWORD_CLASS, dtype=torch.long, device=aux.device)
        aux_neg_ce = F.cross_entropy(aux[nr_t, nt_t], tgt_nw)

    # Event-level aux margin BCE on z_aux = aux_marvin - logsumexp(others).
    aux_pos_peaks = None
    m_pos = m_comp = m_fn = zero
    if y.rows:
        aux_pos_peaks = aux_lse[t(y.rows)].masked_fill(~t(y.events), -torch.inf).max(1).values
        m_pos = _bce_pos(aux_pos_peaks, eps).mean()
    if len(comp_idx):
        mc = _bce_neg(aux_lse[t(comp_idx)], eps)
        m_comp = (0.3 * mc.mean(1) + 0.7 * mc.max(1).values).mean()
    if keep_fn.any():
        m = t(pos_neg_mask[keep_fn])
        mfn = _bce_neg(aux_lse[t(np.flatnonzero(keep_fn))], eps)
        m_fn = (0.5 * (mfn * m).sum(1) / m.sum(1) + 0.5 * mfn.masked_fill(~m, -torch.inf).max(1).values).mean()
    aux_margin_loss = 0.55 * m_pos + 0.30 * m_comp + 0.15 * m_fn

    pos_term = float(loss_cfg.get("pos_weight", 1.5)) * pos
    comp_term = float(loss_cfg.get("comp_weight", 1.1)) * comp
    comp_hard_term = float(loss_cfg.get("comp_hard_weight", 0.7)) * comp_hard
    full_neg_term = float(loss_cfg.get("full_neg_weight", 0.5)) * full_neg
    amb_term = float(loss_cfg.get("amb_weight", 0.25)) * amb
    aux_term = float(loss_cfg.get("aux_weight", 0.35)) * aux_ce
    aux_neg_term = float(loss_cfg.get("stream_aux_neg_weight", 0.15)) * aux_neg_ce
    aux_m_term = float(loss_cfg.get("aux_margin_weight", 0.25)) * aux_margin_loss

    total = (
        pos_term
        + comp_term
        + comp_hard_term
        + full_neg_term
        + amb_term
        + aux_term
        + aux_neg_term
        + aux_m_term
    )
    stats = {
        "loss": float(total.detach().item()),
        "pos": float(pos.detach().item()),
        "comp": float(comp.detach().item()),
        "comp_hard": float(comp_hard.detach().item()),
        "full_neg": float(full_neg.detach().item()),
        "amb": float(amb.detach().item()),
        "aux_ce": float(aux_ce.detach().item()),
        "aux_neg_ce": float(aux_neg_ce.detach().item()),
        "aux_margin": float(aux_margin_loss.detach().item()),
        "events": len(y.rows),
        "aux": len(y.auxiliary),
        "aux_neg_ticks": len(neg_rows),
    }
    if full_peaks is not None:
        stats["peak_full_mean"] = float(full_peaks.detach().mean().item())
        stats["peak_full_min"] = float(full_peaks.detach().min().item())
    if aux_pos_peaks is not None:
        stats["aux_peak_mean"] = float(aux_pos_peaks.detach().mean().item())
    if len(comp_idx):
        mx = logits[t(comp_idx)].detach().max(1).values
        stats["max_comp_mean"] = float(mx.mean().item())
        stats["max_comp_global"] = float(mx.max().item())
        amx = aux_max[t(comp_idx)].detach().max(1).values
        stats["aux_max_comp_global"] = float(amx.max().item())
    return total, stats


@torch.inference_mode()
def evaluate_aux_streaming_quick(net: BCWake, front, dev_split, device: str) -> dict:
    """Fast streaming check comparing wake, aux_max, aux_lse, and 0.5*(wake+aux_lse) on dev."""
    from sentinel.p13.data import scene
    from sentinel.p14.core import match14
    from sentinel.p17.decode import FIRST, STEP
    from sentinel.p17.evaluate import NEG, PRIMARY, emit

    from .arch import RING_FRAMES

    was_training = net.training
    net.eval()
    try:
        ring_offset = (RING_FRAMES - net.rf_frames) * 256

        def _dense_both(chunks):
            carry = np.empty(0, "f")
            zw_l, amax_l, alse_l = [], [], []
            for chunk in chunks:
                x = np.concatenate((carry, chunk))
                n = max(0, 1 + (len(x) - FIRST) // STEP)
                if n:
                    pcm = torch.as_tensor(
                        x[ring_offset : FIRST + (n - 1) * STEP],
                        device=device,
                        dtype=torch.float32,
                    )
                    zw, ax = net(front(pcm)[None, None], auxiliary=True)
                    alse, amax = aux_margins(ax)
                    zw_l.append(zw[0].cpu().numpy())
                    amax_l.append(amax[0].cpu().numpy())
                    alse_l.append(alse[0].cpu().numpy())
                carry = x[n * STEP :].copy()
            if not zw_l:
                e = np.empty(0, "f")
                return e, e, e
            return np.concatenate(zw_l), np.concatenate(amax_l), np.concatenate(alse_l)

        def _run_cond(cond):
            chunks, labels = [], []
            for x, _, rows, _ in scene(dev_split, "marvin", "dev", cond, 60 if cond in NEG else None):
                chunks.append(x)
                labels.extend(rows)
            ends = [r["end"] for r in labels if r["target"]]
            zw, amax, alse = _dense_both(chunks)
            return zw, amax, alse, ends

        all_conds = list(PRIMARY) + list(NEG)
        data = {c: _run_cond(c) for c in all_conds}
        cutoffs = np.arange(-4.0, 10.001, 0.25)
        out = {}
        for sig_name, fn in (
            ("wake", lambda d: d[0]),
            ("aux_max", lambda d: d[1]),
            ("aux_lse", lambda d: d[2]),
            ("combo_0p5_lse", lambda d: 0.5 * (d[0] + d[2])),
        ):
            streams = {c: fn(data[c]) for c in all_conds}
            best_fa1 = None
            for cu in cutoffs:
                cu_f = float(cu)
                fas = [len(emit(streams[n], np.ones(len(streams[n]), dtype=bool), cu_f)) for n in NEG]
                if max(fas) <= 1:
                    hits = []
                    for p in PRIMARY:
                        arr = streams[p]
                        ticks = emit(arr, np.ones(len(arr), dtype=bool), cu_f)
                        hits.append(len(match14(data[p][3], (FIRST + STEP * ticks).tolist())))
                    cand = {
                        "cutoff": cu_f,
                        "hits": hits,
                        "fa": fas,
                        "min_hit": min(hits),
                        "sum_hit": sum(hits),
                    }
                    if best_fa1 is None or (cand["min_hit"], cand["sum_hit"]) > (
                        best_fa1["min_hit"],
                        best_fa1["sum_hit"],
                    ):
                        best_fa1 = cand
            out[sig_name] = {"best_fa_le_1_cont": best_fa1}
        return out
    finally:
        if was_training:
            net.train()


def signature_v3(cfg: dict, front_stats_sha: str) -> str:
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    h.update(front_stats_sha.encode("utf-8"))
    h.update(json.dumps(cfg, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


class TrainerP18V3:
    def __init__(self, train_split, cfg: dict, front_source: Path, device: str, *, wav_cache=None):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
        if float(self.lcfg.get("cut_weight", 0.0)) != 0.0 or float(self.lcfg.get("pair_rank_weight", 0.0)) != 0.0:
            raise ValueError("Stage 1 v3 forbids cut and pair-ranking losses")
        if float(self.lcfg.get("spike_weight", 0.0)) != 0.0:
            raise ValueError("Stage 1 v3 forbids non-zero spike_weight")
        self.device = device
        self.wav_cache = wav_cache
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.train_split = train_split
        self.front, self.front_payload = load_frozen_front_v2(front_source, cfg, device)
        self.front_ref = {k: v.detach().cpu().clone() for k, v in self.front.state_dict().items()}
        self.net = build_p18_v3_net(cfg).to(device)
        self.sig = signature_v3(cfg, self.front_payload["stats_sha256"])
        self.draw = DrawP18V2(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.neg_rng = np.random.default_rng(seed + 999)
        self.ema_decay = float(self.tcfg.get("ema_decay", 0.995))
        self.ema_net = copy.deepcopy(self.net).to(device) if self.ema_decay > 0 else None
        if self.ema_net is not None:
            self.ema_net.load_state_dict(self.net.state_dict(), strict=True)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=lr_at_v2(1, cfg), weight_decay=float(cfg["weight_decay"])
        )
        self.updates = 0
        self.history = []
        self.reviews = []

    def assert_front_frozen(self):
        for k, v in self.front.state_dict().items():
            if not torch.equal(v.detach().cpu(), self.front_ref[k]):
                raise RuntimeError(f"Frozen FrontV2 buffer mutated: {k}")

    def step(self, *, update: bool = True):
        self.net.train()
        self.front.eval()
        epoch = 1 + self.updates // int(self.cfg["steps"])
        lr = lr_at_v2(epoch, self.cfg)
        for g in self.opt.param_groups:
            g["lr"] = lr
        batch = self.draw.batch()
        with torch.no_grad():
            x = self.front(torch.from_numpy(np.stack([s.pcm for s in batch])).to(self.device))[:, None]
        x = freq_mask(
            x,
            int(self.tcfg.get("freq_mask_max_width", 0)),
            float(self.tcfg.get("freq_mask_prob", 0.0)),
            self.aug_rng,
        )
        self.opt.zero_grad(set_to_none=True)
        z, aux = self.net(x, auxiliary=True)
        y = labels_recog_max(batch)
        loss, stats = objective_recog_v3(z, aux, y, self.lcfg, rng=self.neg_rng)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), float(self.cfg["clip"]), error_if_nonfinite=True
        )
        stats["grad_norm"] = float(gnorm.detach().item())
        if update:
            self.opt.step()
            self.updates += 1
            if self.ema_net is not None:
                eff_decay = min(self.ema_decay, (1.0 + self.updates) / (10.0 + self.updates))
                update_ema(self.ema_net, self.net, eff_decay)
        return stats

    def save(self, path: Path):
        state = {
            "net": self.net.state_dict(),
            "ema_net": self.ema_net.state_dict() if self.ema_net is not None else None,
            "front": self.front.state_dict(),
            "front_stats": self.front_payload.get("front_stats", {}),
            "front_source_ckpt_sha256": self.front_payload["source_ckpt_sha256"],
            "front_stats_sha256": self.front_payload["stats_sha256"],
            "opt": self.opt.state_dict(),
            "updates": self.updates,
            "history": self.history,
            "reviews": self.reviews,
            "signature": self.sig,
            "config": self.cfg,
            "n_classes": N_CLASSES_V3,
            "nonword_class": NONWORD_CLASS,
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))


def fit_p18_v3(
    train_split,
    dev_split,
    cfg: dict,
    front_source: Path,
    out_dir,
    *,
    authorized: bool = False,
    device: str = "cuda",
    wav_cache=None,
    deadline_monotonic: float | None = None,
):
    if not authorized:
        raise PermissionError("GPU training requires explicit owner approval.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase 1.8 Stage 1 v3 training must run on CUDA GPU only.")
    if float(cfg["loss"].get("cut_weight", 0.0)) != 0.0 or float(cfg["loss"].get("pair_rank_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v3 forbids cut and pair-ranking losses")
    if float(cfg["loss"].get("spike_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v3 forbids non-zero spike_weight")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18V3(train_split, cfg, front_source, device, wav_cache=wav_cache)
    cost = estimate_p18(trainer.net)
    if not cost["cold"]["fits_deadline"]:
        raise ValueError(f"Cold cycles {cost['cold']['cycles']} exceed deadline!")
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_payload, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [20, 40, 60]))
    ckpt_every = int(cfg.get("checkpoint_every", 10))
    stage1_target = int(cfg.get("stage1_milestone_target", 95))

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}: approaching 1 GPU hour cap.", flush=True)
            trainer.save(out / f"budget_stop_ep{ep - 1:02d}.pt")
            break
        trainer.draw.begin_epoch()
        t0 = time.monotonic()
        acc = defaultdict(list)
        for _ in range(steps):
            st = trainer.step(update=True)
            for k, v in st.items():
                acc[k].append(v)
        trainer.assert_front_frozen()
        max_neg_rep = max(
            (v for p, v in trainer.draw.epoch_uses.items() if not p.startswith("marvin/")),
            default=0,
        )
        rec = {
            "epoch": ep,
            "updates": trainer.updates,
            "seconds": round(time.monotonic() - t0, 2),
            "lr": lr_at_v2(ep, cfg),
            "max_neg_repeat_in_epoch": int(max_neg_rep),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        trainer.history.append(rec)
        (out / "history.json").write_text(json.dumps(trainer.history, indent=2))
        m = rec["metrics"]
        print(
            f"V3 EP {ep:03d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.5f} "
            f"loss={m['loss']:.3f} pos={m['pos']:.3f} comp={m['comp']:.3f} "
            f"aux={m['aux_ce']:.3f} auxNeg={m['aux_neg_ce']:.3f} auxM={m['aux_margin']:.3f} | "
            f"pkF={m.get('peak_full_mean', 0):.2f} apkF={m.get('aux_peak_mean', 0):.2f} "
            f"mxCmp={m.get('max_comp_global', 0):.2f} amxCmp={m.get('aux_max_comp_global', 0):.2f}",
            flush=True,
        )
        if ep % ckpt_every == 0 or ep in review_eps or ep == epochs:
            trainer.save(out / f"epoch_{ep:02d}.pt")
        if ep in review_eps:
            ev_net = copy.deepcopy(trainer.ema_net if trainer.ema_net is not None else trainer.net).eval()
            pick, rep = review_p18(ev_net, trainer.front, dev_split, out, ep, cost, stage1_target=stage1_target)
            aux_sum = evaluate_aux_streaming_quick(ev_net, trainer.front, dev_split, device)
            (out / f"dev_{ep:02d}" / "aux_summary.json").write_text(json.dumps(aux_sum, indent=2))
            print(f"V3 AUX STREAM ep={ep}: {json.dumps(aux_sum)}", flush=True)
            trainer.reviews.append({
                "epoch": ep,
                "frozen_pass": pick["pass"],
                "stage1_v3_met": rep["stage1_milestone_met"],
                "best_fa_le_1": rep["best_fa_le_1"],
                "aux_streaming": aux_sum,
            })
    return trainer.reviews
