"""Phase 1.8 Stage 1 recognition-first FP32 trainer (GPU execution only)."""

import copy
import json
import math
import random
import time
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from sentinel.download import digest
from sentinel.p17b.train import freq_mask, update_ema

from .arch import BCWake
from .budget import estimate_p18
from .evaluate import review_p18
from .front import FrontV2
from .loss import labels_p18, objective_stage1
from .scenes import DrawP18


def build_p18_net(cfg):
    acfg = cfg["arch"]
    stages = [tuple(s) for s in acfg["stages"]]
    return BCWake(
        stem_channels=acfg.get("stem_channels", 8),
        stem_t_stride=acfg.get("stem_t_stride", 2),
        stages=stages,
        taps=tuple(acfg.get("taps", (12, 8, 4, 0))),
        head_hidden=acfg.get("head_hidden", 24),
        n_classes=acfg.get("n_classes", 35),
        dropout=acfg.get("dropout", 0.05),
    )


def lr_at(epoch, cfg):
    warm = int(cfg["warmup"])
    if epoch <= warm:
        return float(cfg["peak_lr"]) * epoch / max(1, warm)
    frac = (epoch - warm) / max(1, int(cfg["epochs"]) - warm)
    floor = float(cfg["floor_fraction"])
    return float(cfg["peak_lr"]) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def signature_p18(cfg):
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()


class TrainerP18:
    def __init__(self, train_split, cfg, device, *, wav_cache=None):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
        self.device = device
        self.wav_cache = wav_cache
        self.sig = signature_p18(cfg)
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.train_split = train_split
        self.draw = DrawP18(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.front = FrontV2(power_floor=float(cfg["frontend"].get("power_floor", 1e-6))).to(device)
        self.net = build_p18_net(cfg).to(device)
        self.ema_decay = float(self.tcfg.get("ema_decay", 0.995))
        self.ema_net = copy.deepcopy(self.net).to(device) if self.ema_decay > 0 else None
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=lr_at(1, cfg), weight_decay=float(cfg["weight_decay"])
        )
        self.updates = 0
        self.history = []
        self.reviews = []

        # Fit FrontV2 mean/std exclusively on train-only non-digital-zero frames.
        norm_draw = DrawP18(train_split, cfg, seed=seed + 100, wav_cache=wav_cache)
        pcm_batches = [
            torch.from_numpy(np.stack([s.pcm for s in norm_draw.batch()])).to(device)
            for _ in range(int(cfg["norm_batches"]))
        ]
        self.front_stats = self.front.fit_active(
            torch.cat(pcm_batches, dim=0),
            active_margin_bits=float(cfg["frontend"].get("active_margin_bits", 1.0)),
        )
        if self.ema_net is not None:
            self.ema_net.load_state_dict(self.net.state_dict())

    def step(self):
        self.net.train()
        epoch = 1 + self.updates // int(self.cfg["steps"])
        lr = lr_at(epoch, self.cfg)
        for g in self.opt.param_groups:
            g["lr"] = lr
        batch = self.draw.batch()
        x = self.front(torch.from_numpy(np.stack([s.pcm for s in batch])).to(self.device))[:, None]
        x = freq_mask(
            x,
            int(self.tcfg.get("freq_mask_max_width", 0)),
            float(self.tcfg.get("freq_mask_prob", 0.0)),
            self.aug_rng,
        )
        self.opt.zero_grad(set_to_none=True)
        z, aux = self.net(x, auxiliary=True)
        y = labels_p18(batch)
        loss, stats = objective_stage1(z, aux, y, self.lcfg)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            self.net.parameters(), float(self.cfg["clip"]), error_if_nonfinite=True
        )
        stats["grad_norm"] = float(gnorm.detach().item())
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
            "front_stats": self.front_stats,
            "opt": self.opt.state_dict(),
            "updates": self.updates,
            "history": self.history,
            "reviews": self.reviews,
            "signature": self.sig,
            "config": self.cfg,
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))


def fit_p18(
    train_split,
    dev_split,
    cfg,
    out_dir,
    *,
    authorized=False,
    device="cuda",
    wav_cache=None,
    deadline_monotonic=None,
):
    if not authorized:
        raise PermissionError("GPU training requires explicit owner approval.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Phase 1.8 training must run on CUDA GPU only.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18(train_split, cfg, device, wav_cache=wav_cache)
    cost = estimate_p18(trainer.net)
    if not cost["cold"]["fits_deadline"]:
        raise ValueError(f"Cold cycles {cost['cold']['cycles']} exceed deadline!")
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_stats, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [20, 40, 60]))
    ckpt_every = int(cfg.get("checkpoint_every", 10))
    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}: approaching 1 GPU hour cap.", flush=True)
            trainer.save(out / f"budget_stop_ep{ep - 1:02d}.pt")
            break
        t0 = time.monotonic()
        acc = defaultdict(list)
        for _ in range(steps):
            st = trainer.step()
            for k, v in st.items():
                acc[k].append(v)
        rec = {
            "epoch": ep,
            "updates": trainer.updates,
            "seconds": round(time.monotonic() - t0, 2),
            "lr": lr_at(ep, cfg),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        trainer.history.append(rec)
        (out / "history.json").write_text(json.dumps(trainer.history, indent=2))
        m = rec["metrics"]
        print(
            f"EP {ep:03d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.5f} "
            f"loss={m['loss']:.3f} pos={m['pos']:.3f} comp={m['comp']:.3f} "
            f"aux={m['aux_ce']:.3f} pk_full={m.get('peak_full_mean',0):.2f} "
            f"pk_comp={m.get('max_comp_mean',0):.2f}",
            flush=True,
        )
        if ep % ckpt_every == 0 or ep in review_eps or ep == epochs:
            trainer.save(out / f"epoch_{ep:02d}.pt")
        if ep in review_eps:
            ev_net = copy.deepcopy(trainer.ema_net if trainer.ema_net is not None else trainer.net).eval()
            pick, rep = review_p18(ev_net, trainer.front, dev_split, out, ep, cost)
            trainer.reviews.append({"epoch": ep, "frozen_pass": pick["pass"], "stage1_met": rep["stage1_milestone_met"]})
    return trainer.reviews
