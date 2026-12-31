"""Phase 1.7b FP32 trainer: EMA, BN recalibration, FreqMask, RAM cache, full loss logging."""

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
import yaml

from sentinel.download import digest
from sentinel.p14.model import Front
from sentinel.p17.budget import estimate
from sentinel.p17.model import Wake
from sentinel.p17.scenes import partitions, verify_audio
from sentinel.p17.verify import parity

from .arch import WakeV2, estimate_v2, parity_v2
from .evaluate import export_if_passed, review_p17b, select
from .loss import labels, objective
from .scenes import DrawB


def build_net(cfg):
    acfg = cfg.get("arch")
    if not acfg or acfg.get("type", "wake") == "wake":
        return Wake()
    if acfg["type"] == "wake_v2":
        return WakeV2(
            channels=acfg.get("channels", cfg.get("channels", (8, 20, 40, 64, 96))),
            dilations=acfg.get("dilations", (1, 1, 2, 4, 4)),
            freq_mode=acfg.get("freq_mode", "weight"),
            mix_h=acfg.get("mix_h", 64),
            head_mode=acfg.get("head_mode", "mlp_diff"),
            head_hidden=acfg.get("head_hidden", 16),
            taps=acfg.get("taps", (8, 0)),
            aux_all_taps=acfg.get("aux_all_taps", False),
        )
    raise ValueError(f"Unknown arch type: {acfg['type']}")


def rate(epoch, cfg):
    warm = int(cfg["warmup"])
    if epoch <= warm:
        return float(cfg["peak_lr"]) * epoch / warm
    fraction = (epoch - warm) / max(1, int(cfg["epochs"]) - warm)
    floor = float(cfg["floor_fraction"])
    return float(cfg["peak_lr"]) * (
        floor + (1.0 - floor) * (1.0 + math.cos(math.pi * fraction)) / 2.0
    )


def samples(batch, device):
    return torch.from_numpy(np.stack([s.pcm[1792:] for s in batch])).to(device)


def freq_mask(x, max_width, prob, rng):
    """Training-only Mel frequency mask (never masks time, preserving final /n/)."""
    if prob <= 0.0 or max_width <= 0:
        return x
    B, _, _, F = x.shape
    out = x.clone()
    for i in range(B):
        if rng.random() < prob:
            w = int(rng.integers(1, max_width + 1))
            f0 = int(rng.integers(0, max(1, F - w + 1)))
            out[i, :, :, f0 : f0 + w] = 0.0
    return out


def signature(cfg):
    h = sha256()
    for p in sorted(Path("sentinel/p17b").glob("*.py")):
        h.update(p.read_bytes())
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()


@torch.no_grad()
def update_ema(ema_net, net, decay):
    for ep, p in zip(ema_net.parameters(), net.parameters(), strict=True):
        ep.mul_(decay).add_(p, alpha=1.0 - decay)
    for eb, b in zip(ema_net.buffers(), net.buffers(), strict=True):
        eb.copy_(b)


@torch.no_grad()
def recalibrate_bn(net, front, train_split, cfg, device, *, wav_cache=None):
    """Reset and re-estimate BN running stats on unpaired, train-only streams (0 deploy cost)."""
    tcfg = cfg.get("train", {})
    n_batches = int(tcfg.get("bn_recal_batches", 80))
    if n_batches <= 0:
        return
    # Use a dedicated draw seed distinct from training and norm fit.
    recal_cfg = copy.deepcopy(cfg)
    recal_draw = DrawB(train_split, recal_cfg, seed=int(cfg["seed"]) + 777, wav_cache=wav_cache)
    pure_sil_frac = float(tcfg.get("bn_recal_pure_silence_frac", 0.05))
    bn_layers = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    old_mom = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None  # exact cumulative average
    was_training = net.training
    net.train()
    try:
        for _ in range(n_batches):
            b = recal_draw.batch()
            # Keep realistic balance without 2/64 pure-zero skew.
            picked = []
            for s in b:
                if s.scene == "silence" and recal_draw.rng.random() > pure_sil_frac * 4:
                    continue
                picked.append(s)
            if not picked:
                picked = b
            x = front(samples(picked, device))[:, None]
            net(x, auxiliary=False)
    finally:
        for m, mom in zip(bn_layers, old_mom, strict=True):
            m.momentum = mom
        net.train(was_training)


class TrainerB:
    def __init__(self, train, cfg, device, *, resume=None, wav_cache=None):
        self.cfg = cfg
        self.lcfg = cfg.get("loss", {})
        self.tcfg = cfg.get("train", {})
        self.device = device
        self.wav_cache = wav_cache
        self.sig = signature(cfg)
        seed = int(cfg["seed"])
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.train_split = train
        self.draw = DrawB(train, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.front = Front().to(device)
        self.net = build_net(cfg).to(device)
        self.ema_decay = float(self.tcfg.get("ema_decay", 0.0))
        self.ema_net = copy.deepcopy(self.net).to(device) if self.ema_decay > 0 else None
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=rate(1, cfg), weight_decay=float(cfg["weight_decay"])
        )
        self.updates = 0
        self.history = []
        self.reviews = []
        if resume is not None:
            self.restore(resume)
        else:
            norm = DrawB(train, cfg, seed=seed + 100, wav_cache=wav_cache)
            self.front.fit(
                torch.cat(
                    [samples(norm.batch(), device) for _ in range(int(cfg["norm_batches"]))]
                )
            )
            if self.ema_net is not None:
                self.ema_net.load_state_dict(self.net.state_dict())

    def step(self, update=True):
        if self.updates >= int(self.cfg["epochs"]) * int(self.cfg["steps"]):
            raise ValueError("fit budget exhausted")
        self.net.train()
        epoch = 1 + self.updates // int(self.cfg["steps"])
        lr = rate(epoch, self.cfg)
        for group in self.opt.param_groups:
            group["lr"] = lr
        batch = self.draw.batch()
        x = self.front(samples(batch, self.device))[:, None]
        x = freq_mask(
            x,
            int(self.tcfg.get("freq_mask_max_width", 0)),
            float(self.tcfg.get("freq_mask_prob", 0.0)),
            self.aug_rng,
        )
        self.opt.zero_grad(set_to_none=True)
        z, aux = self.net(x, auxiliary=True)
        y = labels(batch, aux_cut_class=bool(self.lcfg.get("aux_cut_class", True)))
        loss, stats = objective(z, aux, y, self.lcfg, batch=batch)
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
                # Warm up EMA early so epoch 1-5 random weights don't linger.
                eff_decay = min(self.ema_decay, (1.0 + self.updates) / (10.0 + self.updates))
                update_ema(self.ema_net, self.net, eff_decay)
            self.draw.count["aux_windows"] += stats["aux"]
            self.draw.count["skipped_full_neg"] += stats["skipped_full_neg"]
        return stats

    def eval_model(self):
        """Return a frozen evaluation copy (EMA + recalibrated BN if configured)."""
        base = self.ema_net if self.ema_net is not None else self.net
        ev = copy.deepcopy(base).to(self.device)
        if int(self.tcfg.get("bn_recal_batches", 0)) > 0:
            recalibrate_bn(ev, self.front, self.train_split, self.cfg, self.device, wav_cache=self.wav_cache)
        ev.eval()
        return ev

    def save(self, path, *, eval_net=None):
        if path.exists() or path.with_suffix(".sha256").exists():
            raise FileExistsError(path)
        rng = np.random.get_state()
        state = {
            "net": self.net.state_dict(),
            "front": self.front.state_dict(),
            "opt": self.opt.state_dict(),
            "updates": self.updates,
            "sampler": self.draw.state(),
            "aug_rng": copy.deepcopy(self.aug_rng.bit_generator.state),
            "history": self.history,
            "reviews": self.reviews,
            "python": random.getstate(),
            "numpy": (rng[0], rng[1].tolist(), *rng[2:]),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if self.device == "cuda" else None,
            "signature": self.sig,
            "version": str(torch.__version__),
            "device": self.device,
        }
        if self.ema_net is not None:
            state["ema_net"] = self.ema_net.state_dict()
        if eval_net is not None:
            state["eval_net"] = eval_net.state_dict()
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))

    def restore(self, path):
        if digest(path) != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("checkpoint digest")
        s = torch.load(path, map_location="cpu", weights_only=True)
        if (s["signature"], s["version"], s["device"]) != (
            self.sig,
            str(torch.__version__),
            self.device,
        ):
            raise ValueError("resume mismatch")
        self.net.load_state_dict(s["net"])
        self.front.load_state_dict(s["front"])
        self.opt.load_state_dict(s["opt"])
        if self.ema_net is not None and "ema_net" in s:
            self.ema_net.load_state_dict(s["ema_net"])
        self.draw.restore(s["sampler"])
        if "aug_rng" in s:
            self.aug_rng.bit_generator.state = s["aug_rng"]
        self.updates, self.history, self.reviews = s["updates"], s["history"], s["reviews"]
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        if self.device == "cuda":
            torch.cuda.set_rng_state(s["cuda"])


def fit_p17b(root, out, cfg, *, authorized=False, hours=0.0, resume=None, preverified=None, wav_cache=None):
    """Run one guarded FP32 experiment on CUDA, reusing pre-verified (parts, manifests)."""
    if not authorized:
        raise PermissionError("GPU fit requires authorization")
    if not torch.cuda.is_available() or hours <= 0:
        raise RuntimeError("CUDA and positive remaining session hours required")
    start = time.monotonic()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if preverified is not None:
        parts, manifests = preverified
    else:
        parts = partitions(root, dev=True)
        manifests = verify_audio(parts)
    if wav_cache is None and bool(cfg.get("train", {}).get("cache_wavs", True)):
        wav_cache = {}
    t = TrainerB(parts["train"], cfg, "cuda", resume=resume, wav_cache=wav_cache)
    is_v2 = isinstance(t.net, WakeV2)
    cost = estimate_v2(t.net) if is_v2 else estimate(t.net)
    par_fn = parity_v2 if is_v2 else parity
    is_teacher = bool(cfg.get("diagnostic_teacher", False))
    if not is_teacher and max(cost[k]["cycles"] for k in ("cold", "warm")) > int(cfg["cycles"]):
        raise ValueError("timing budget exceeded")
    if not is_v2 and not is_teacher and int(cost["deployed"]) != 31533:
        raise ValueError(f"deployed param count changed: {cost['deployed']}")

    # Quick preflight check (no redundant WAV re-hashing!)
    probe = out / "preflight.pt"
    if not probe.exists():
        t.save(probe)
    pcm = t.draw.batch()[0].pcm
    par = par_fn(t.net.eval(), t.front, pcm)
    print("Parity", par, flush=True)
    t.step(update=False)
    torch.cuda.synchronize()
    tick = time.monotonic()
    for _ in range(4):
        t.step(update=False)
    torch.cuda.synchronize()
    seconds = (time.monotonic() - tick) / 4
    t.restore(probe)
    preflight = {
        "name": cfg.get("name"),
        "signature": t.sig,
        "manifests": manifests,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "seconds_per_dry_step": seconds,
        "parity": par,
        "cost": {
            "deployed": cost["deployed"],
            "cold_cycles": cost["cold"]["cycles"],
            "warm_cycles": cost["warm"]["cycles"],
            "banks_32k": cost.get("banks_32k", 13),
        },
        "hours": hours,
    }
    (out / "preflight.json").write_text(json.dumps(preflight, indent=2))
    print(json.dumps(preflight, indent=2), flush=True)

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_epochs = {int(e) for e in cfg["review"]}
    ckpt_every = int(cfg["checkpoint_every"])
    eval_raw_too = bool(cfg.get("train", {}).get("eval_raw_too", False))
    eval_raw_epochs = {int(e) for e in cfg.get("train", {}).get("eval_raw_epochs", cfg["review"])}
    done_reviews = {r["epoch"] for r in t.reviews}

    for epoch in range(t.updates // steps + 1, epochs + 1):
        rem_steps = epochs * steps - t.updates
        rem_revs = len([e for e in review_epochs if e >= epoch and e not in done_reviews])
        elapsed_total = time.monotonic() - start
        if elapsed_total >= hours * 3600:
            raise RuntimeError(f"Session budget exhausted ({elapsed_total / 3600:.2f} h)")
        # When wav_cache is enabled, the first ~10 epochs read cold FUSE WAVs before
        # steady-state RAM cache throughput (~0.13s/step). Always enforce hard elapsed limit.
        if epoch >= 12 or wav_cache is None:
            need = rem_steps * seconds * 1.4 + 300 * rem_revs
            if need > hours * 3600 - elapsed_total:
                raise RuntimeError(f"Insufficient session budget ({need / 3600:.2f} h needed)")
        then = time.monotonic()
        agg = defaultdict(list)
        for _ in range(steps):
            st = t.step(update=True)
            for k, v in st.items():
                if isinstance(v, (int, float)):
                    agg[k].append(v)
        elapsed = time.monotonic() - then
        seconds = elapsed / steps
        means = {k: float(np.mean(v)) for k, v in agg.items()}
        row = {
            "epoch": epoch,
            "updates": t.updates,
            "seconds": elapsed,
            "lr": rate(epoch, cfg),
            "metrics": means,
            "wav_cache_size": len(wav_cache) if wav_cache is not None else 0,
        }
        t.history.append(row)
        print(
            f"EP {epoch:02d}/{epochs} u={t.updates} {elapsed:.1f}s "
            f"loss={means['loss']:.3f} pos={means['pos']:.3f} cut={means['cut']:.3f} "
            f"rank={means['pair_rank']:.3f} comp={means['comp']:.3f} hard={means['comp_hard']:.3f} "
            f"fn={means['full_neg']:.3f} aux={means['aux_ce']:.3f} gn={means['grad_norm']:.2f} | "
            f"pkF={means.get('peak_full_mean', 0):.2f} pkCs={means.get('peak_cut_silence', 0):.2f} "
            f"pkCn={means.get('peak_cut_noise', 0):.2f} pkCp={means.get('peak_cut_speech', 0):.2f} "
            f"mxC={means.get('max_comp_mean', 0):.2f}",
            flush=True,
        )
        (out / "history.json").write_text(json.dumps(t.history, indent=2))
        ev_net = None
        eval_cost = (
            {**cost, "cold": {"cycles": 1250504}, "warm": {"cycles": 235014}}
            if is_teacher
            else cost
        )
        if epoch in review_epochs:
            ev_net = t.eval_model()
            pick, _ = review_p17b(ev_net, t.front, parts["dev"], out, epoch, eval_cost, sig=t.sig, parity_fn=par_fn)
            t.reviews.append(pick)
            done_reviews.add(epoch)
            if eval_raw_too and epoch in eval_raw_epochs:
                review_p17b(t.net.eval(), t.front, parts["dev"], out, epoch, eval_cost, tag="raw", sig=t.sig, parity_fn=par_fn)
        if epoch % ckpt_every == 0 or epoch in review_epochs:
            ckpt = out / f"epoch_{epoch:02d}.pt"
            if not ckpt.exists():
                t.save(ckpt, eval_net=ev_net)
    decision = select(t.reviews)
    (out / "decision.json").write_text(json.dumps(decision, indent=2, allow_nan=False))
    export_info = None if is_teacher else export_if_passed(decision, out, lambda: build_net(cfg), Front, cfg, t.sig)
    status = {
        "name": cfg.get("name"),
        "signature": t.sig,
        "state": "development_passed" if decision["status"] != "failed" else "development_failed",
        "updates": t.updates,
        "decision": decision,
        "export": export_info,
        "elapsed_seconds": time.monotonic() - start,
    }
    (out / "status.json").write_text(json.dumps(status, indent=2))
    print("FINAL STATUS:", status["state"], flush=True)
    return status


def load_cfg(path):
    return yaml.safe_load(Path(path).read_text())
