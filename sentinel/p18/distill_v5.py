"""Phase 1.8 Stage 1 v5: 2-teacher ensemble distillation (V3_e60 + V4_e70) into ONE BCWake student.

Distills the verified variance-reduced 2-teacher ensemble (0.5*V3_e60 + 0.5*V4_e70:
W2_max=1.037, W1_max=1.811, FA<=5=96/94/89, FA<=10=97/94/92, pre_supp@-1.0=102/100/99)
into a SINGLE hardware-identical BCWake C56_h24 (aux36) student (zero extra ASIC cost!).

Strictly preserves: frozen Stage 1 FrontV2, cut_weight=0, pair_rank_weight=0, spike_weight=0,
train-only data, zero cal/test access.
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
from sentinel.p17b.train import freq_mask, update_ema

from .budget import estimate_p18
from .evaluate import review_p18
from .recog_max import DrawP18V2, labels_recog_max, load_frozen_front_v2, lr_at_v2
from .recog_v3 import (
    N_CLASSES_V3,
    NONWORD_CLASS,
    build_p18_v3_net,
    evaluate_aux_streaming_quick,
    objective_recog_v3,
)


def _load_teacher(ckpt_path: Path, expected_sha: str, cfg: dict, device: str):
    ckpt_path = Path(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "source_ckpt_sha256" in state:
        actual_sha = str(state["source_ckpt_sha256"])
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Teacher source SHA-256 mismatch: {actual_sha} != {expected_sha}")
    else:
        actual_sha = digest(ckpt_path)
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"Teacher SHA-256 mismatch: {actual_sha} != {expected_sha}")
    t_arch = state.get("arch")
    if t_arch is None and isinstance(state.get("config"), dict):
        t_arch = state["config"].get("arch")
    t_cfg = {**cfg, "arch": t_arch} if t_arch is not None else cfg
    net = build_p18_v3_net(t_cfg).to(device)
    net.load_state_dict(state["ema_net"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, actual_sha


def distill_loss_terms(
    z_s: torch.Tensor,
    aux_s: torch.Tensor,
    z_t: torch.Tensor,
    aux_t: torch.Tensor,
    loss_cfg: dict,
    wake_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (wake_kd_loss, aux_kd_loss) from frozen 2-teacher averaged logits."""
    kd_beta = float(loss_cfg.get("kd_wake_beta", 1.0))
    if wake_mask is not None:
        if wake_mask.any():
            wake_kd = F.smooth_l1_loss(z_s[wake_mask], z_t[wake_mask], beta=kd_beta)
        else:
            wake_kd = z_s.sum() * 0.0
    else:
        wake_kd = F.smooth_l1_loss(z_s, z_t, beta=kd_beta)

    temp = float(loss_cfg.get("kd_aux_temp", 2.0))
    log_p_s = F.log_softmax(aux_s / temp, dim=-1)
    p_t = F.softmax(aux_t / temp, dim=-1)
    aux_kd = F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp) / max(1, aux_s.shape[1])
    return wake_kd, aux_kd


def signature_v5(cfg: dict, front_sha: str, t1_sha: str, t2_sha: str) -> str:
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    for s in (front_sha, t1_sha, t2_sha, json.dumps(cfg, sort_keys=True)):
        h.update(s.encode("utf-8"))
    return h.hexdigest()


class TrainerP18V5Distill:
    def __init__(
        self,
        train_split,
        cfg: dict,
        front_source: Path,
        teacher1_ckpt: Path,
        teacher2_ckpt: Path,
        device: str,
        *,
        wav_cache=None,
    ):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
        for k in ("cut_weight", "pair_rank_weight", "spike_weight"):
            if float(self.lcfg.get(k, 0.0)) != 0.0:
                raise ValueError(f"Stage 1 v5 forbids non-zero {k}")
        self.device = device
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.front, self.front_payload = load_frozen_front_v2(front_source, cfg, device)
        self.front_ref = {k: v.detach().cpu().clone() for k, v in self.front.state_dict().items()}
        self.t1, self.t1_sha = _load_teacher(
            teacher1_ckpt, cfg.get("teacher1_sha256", ""), cfg, device
        )
        self.t2, self.t2_sha = _load_teacher(
            teacher2_ckpt, cfg.get("teacher2_sha256", ""), cfg, device
        )
        self.net = build_p18_v3_net(cfg).to(device)
        self.sig = signature_v5(cfg, self.front_payload["stats_sha256"], self.t1_sha, self.t2_sha)
        self.draw = DrawP18V2(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.neg_rng = np.random.default_rng(seed + 999)
        self.ema_decay = float(self.tcfg.get("ema_decay", 0.995))
        self.ema_net = copy.deepcopy(self.net).to(device)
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
                raise RuntimeError(f"Frozen FrontV2 mutated: {k}")

    def step(self, *, update: bool = True):
        self.net.train()
        self.front.eval()
        self.t1.eval()
        self.t2.eval()
        epoch = 1 + self.updates // int(self.cfg["steps"])
        lr = lr_at_v2(epoch, self.cfg)
        for g in self.opt.param_groups:
            g["lr"] = lr
        batch = self.draw.batch()
        with torch.no_grad():
            x_clean = self.front(
                torch.from_numpy(np.stack([s.pcm for s in batch])).to(self.device)
            )[:, None]
            x = freq_mask(
                x_clean.clone(),
                int(self.tcfg.get("freq_mask_max_width", 0)),
                float(self.tcfg.get("freq_mask_prob", 0.0)),
                self.aug_rng,
            )
            # Teachers evaluate the unmasked input (clean soft targets even when student sees FreqMask!).
            z1, a1 = self.t1(x_clean, auxiliary=True)
            z2, a2 = self.t2(x_clean, auxiliary=True)
            w1 = float(self.lcfg.get("teacher1_weight", 0.5))
            z_t = w1 * z1 + (1.0 - w1) * z2
            aux_t = w1 * a1 + (1.0 - w1) * a2

        self.opt.zero_grad(set_to_none=True)
        z_s, aux_s = self.net(x, auxiliary=True)
        y = labels_recog_max(batch)
        hard_loss, stats = objective_recog_v3(z_s, aux_s, y, self.lcfg, rng=self.neg_rng)
        wake_mask = None
        if bool(self.lcfg.get("kd_wake_pos_only", False)):
            wake_mask = torch.zeros_like(z_s, dtype=torch.bool)
            if y.rows:
                rows_t = torch.as_tensor(y.rows, device=z_s.device)
                ev_t = torch.as_tensor(y.events, device=z_s.device, dtype=torch.bool)
                wake_mask[rows_t] = ev_t
        wake_kd, aux_kd = distill_loss_terms(z_s, aux_s, z_t, aux_t, self.lcfg, wake_mask=wake_mask)
        kw = float(self.lcfg.get("kd_wake_weight", 0.40))
        ka = float(self.lcfg.get("kd_aux_weight", 0.25))
        total = hard_loss + kw * wake_kd + ka * aux_kd
        if not torch.isfinite(total):
            raise ValueError("nonfinite loss")
        total.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), float(self.cfg["clip"]), error_if_nonfinite=True
        )
        stats["loss"] = float(total.detach().item())
        stats["hard_loss"] = float(hard_loss.detach().item())
        stats["wake_kd"] = float(wake_kd.detach().item())
        stats["aux_kd"] = float(aux_kd.detach().item())
        stats["grad_norm"] = float(gnorm.detach().item())
        if update:
            self.opt.step()
            self.updates += 1
            eff_decay = min(self.ema_decay, (1.0 + self.updates) / (10.0 + self.updates))
            update_ema(self.ema_net, self.net, eff_decay)
        return stats

    def save(self, path: Path):
        state = {
            "net": self.net.state_dict(),
            "ema_net": self.ema_net.state_dict(),
            "front": self.front.state_dict(),
            "front_stats": self.front_payload.get("front_stats", {}),
            "front_source_ckpt_sha256": self.front_payload["source_ckpt_sha256"],
            "front_stats_sha256": self.front_payload["stats_sha256"],
            "teacher1_sha256": self.t1_sha,
            "teacher2_sha256": self.t2_sha,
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


def fit_p18_v5(
    train_split,
    dev_split,
    cfg: dict,
    front_source: Path,
    teacher1_ckpt: Path,
    teacher2_ckpt: Path,
    out_dir,
    *,
    authorized: bool = False,
    device: str = "cuda",
    wav_cache=None,
    deadline_monotonic: float | None = None,
):
    if not authorized:
        raise PermissionError("GPU training requires explicit authorization.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Stage 1 v5 distillation must run on CUDA GPU only.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18V5Distill(
        train_split, cfg, front_source, teacher1_ckpt, teacher2_ckpt, device, wav_cache=wav_cache
    )
    cost = estimate_p18(trainer.net)
    if not cost["cold"]["fits_deadline"]:
        raise ValueError(f"Cold cycles {cost['cold']['cycles']} exceed deadline!")
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_payload, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [40, 55, 70]))
    ckpt_every = int(cfg.get("checkpoint_every", 10))
    stage1_target = int(cfg.get("stage1_milestone_target", 95))

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}", flush=True)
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
        rec = {
            "epoch": ep,
            "updates": trainer.updates,
            "seconds": round(time.monotonic() - t0, 2),
            "lr": lr_at_v2(ep, cfg),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        trainer.history.append(rec)
        (out / "history.json").write_text(json.dumps(trainer.history, indent=2))
        m = rec["metrics"]
        print(
            f"V5 EP {ep:03d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.5f} "
            f"loss={m['loss']:.3f} hard={m['hard_loss']:.3f} wKD={m['wake_kd']:.3f} aKD={m['aux_kd']:.3f} "
            f"pkF={m.get('peak_full_mean', 0):.2f} mxCmp={m.get('max_comp_global', 0):.2f}",
            flush=True,
        )
        if ep % ckpt_every == 0 or ep in review_eps or ep == epochs:
            trainer.save(out / f"epoch_{ep:02d}.pt")
        if ep in review_eps:
            ev_net = copy.deepcopy(trainer.ema_net).eval()
            pick, rep = review_p18(ev_net, trainer.front, dev_split, out, ep, cost, stage1_target=stage1_target)
            aux_sum = evaluate_aux_streaming_quick(ev_net, trainer.front, dev_split, device)
            (out / f"dev_{ep:02d}" / "aux_summary.json").write_text(json.dumps(aux_sum, indent=2))
            print(f"V5 AUX STREAM ep={ep}: {json.dumps(aux_sum)}", flush=True)
            trainer.reviews.append({
                "epoch": ep,
                "frozen_pass": pick["pass"],
                "stage1_v5_met": rep["stage1_milestone_met"],
                "best_fa_le_1": rep["best_fa_le_1"],
                "aux_streaming": aux_sum,
            })
    return trainer.reviews
