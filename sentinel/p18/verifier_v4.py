"""Phase 1.8 Conditional Endpoint Verifier v4: order-preserving temporal pyramid (V4_9k_mel32_ord).

Fixes the two verified bottlenecks in VerifV1/VerifV3 (ce=0.90, mrg=0.37 underfitting):
1. 32x32 Mel tail (512 ms @ 16 ms hop) with ONLY ONE stride-2 conv (dw1 s=2 -> dw2 s=1)
   instead of two stride-2 blurs (64 ms hop).
2. Ordered 4-segment temporal pyramid + explicit final frame (5 * 12 = 60 dims) instead
   of global mean pooling that blurred m-a-r-v vs m-a-r-v-i-n.
3. ~7k params (fits inside 3x32 KiB with ~5.9 KB free in M2, Opt2a +1V=122.2ms, Opt2c +1V=118.4ms),
   light dropout (0.08), 60 epochs, and raw 4-class dev logit export for neg vs cut diagnosis.
"""

import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sentinel.download import digest
from sentinel.p14.core import TARGET
from sentinel.p17.evaluate import NEG, PRIMARY

from .verifier import (
    accept_score,
    evaluate_verifier_dev,
    load_frozen_stage1,
    objective_verifier,
)
from .verifier_v2 import (
    mine_verifier_v2_dataset,
    precompute_dev_bcwake_features,
    score_precomputed_dev,
)


def _aux_margin_max(aux_raw: torch.Tensor) -> torch.Tensor:
    n_cls = aux_raw.shape[-1]
    idx = [i for i in range(n_cls) if i != TARGET]
    return aux_raw[..., TARGET] - aux_raw[..., idx].max(dim=-1).values


class VerifV4(nn.Module):
    """Order-preserving conditional endpoint verifier (4-class: neg, cut_ab, cut_co, full)."""

    def __init__(
        self,
        *,
        mel_frames: int = 32,
        channels: int = 28,
        bottleneck: int = 12,
        emb_proj_dim: int = 10,
        aux_dim: int = 36,
        aux_proj_dim: int = 16,
        hidden_dim: int = 28,
        n_taps: int = 4,
        emb_dim: int = 56,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.mel_frames = int(mel_frames)
        self.channels = int(channels)
        self.bottleneck = int(bottleneck)
        self.emb_proj_dim = int(emb_proj_dim)
        self.aux_dim = int(aux_dim)
        self.aux_proj_dim = int(aux_proj_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_taps = int(n_taps)

        # Single stride-2 downsample + stride-1 refinement preserves 32 ms ordering (no 64 ms blur).
        self.dw1 = nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=0, groups=32, bias=False)
        self.pw1 = nn.Conv1d(32, channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)

        self.dw2 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=0, groups=channels, bias=False)
        self.pw2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)

        self.pw3 = nn.Conv1d(channels, bottleneck, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(bottleneck)

        self.emb_proj = nn.Linear(emb_dim, emb_proj_dim, bias=False)
        self.emb_bn = nn.BatchNorm1d(emb_proj_dim)

        self.aux_proj = nn.Linear(aux_dim, aux_proj_dim, bias=False)
        self.aux_bn = nn.BatchNorm1d(aux_proj_dim)

        in_dim = 5 * bottleneck + n_taps * emb_proj_dim + aux_proj_dim + 2
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 4)

    def forward(
        self,
        mel_tail: torch.Tensor,
        ordered_emb: torch.Tensor,
        z_wake: torch.Tensor,
        aux_raw: torch.Tensor,
        margin_max: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mel_tail.ndim == 4:
            mel_tail = mel_tail.squeeze(1)
        x = mel_tail.transpose(1, 2)  # (B, 32, F_t)
        x = F.relu(self.bn1(self.pw1(self.dw1(x))))
        x = F.relu(self.bn2(self.pw2(self.dw2(x))))
        x = F.relu(self.bn3(self.pw3(x)))  # (B, bottleneck, T_out)

        # Ordered 4-segment temporal pyramid + explicit final frame (zero global mean blur!).
        t_out = x.shape[-1]
        if t_out < 4:
            raise ValueError(f"Expected >= 4 temporal steps after convs, got {t_out}")
        b0 = t_out // 4
        b1 = t_out // 2
        b2 = (3 * t_out) // 4
        m_feat = torch.cat(
            (
                x[..., :b0].mean(dim=-1),
                x[..., b0:b1].mean(dim=-1),
                x[..., b1:b2].mean(dim=-1),
                x[..., b2:].mean(dim=-1),
                x[..., -1],
            ),
            dim=-1,
        )  # (B, 5 * bottleneck)

        b, nt, d = ordered_emb.shape
        e = self.emb_proj(ordered_emb.reshape(b * nt, d))
        e = F.relu(self.emb_bn(e)).view(b, nt * self.emb_proj_dim)
        a = F.relu(self.aux_bn(self.aux_proj(aux_raw)))

        if margin_max is None:
            margin_max = _aux_margin_max(aux_raw)
        scalars = torch.stack((z_wake.reshape(b), margin_max.reshape(b)), dim=-1)
        h = self.drop(F.relu(self.fc1(torch.cat((m_feat, e, a, scalars), dim=-1))))
        return self.fc2(h)


def build_verifier_v4(cfg: dict) -> VerifV4:
    vc = cfg["verifier"]
    return VerifV4(
        mel_frames=int(vc.get("mel_frames", 32)),
        channels=int(vc.get("channels", 28)),
        bottleneck=int(vc.get("bottleneck", 12)),
        emb_dim=int(vc.get("emb_dim", 56)),
        emb_proj_dim=int(vc.get("emb_proj_dim", 10)),
        aux_dim=int(vc.get("aux_dim", 36)),
        aux_proj_dim=int(vc.get("aux_proj_dim", 16)),
        hidden_dim=int(vc.get("hidden_dim", 28)),
        dropout=float(vc.get("dropout", 0.08)),
    )


def _rank_key_v4(rep: dict) -> tuple:
    imm = rep.get("best_imm_fa_le_1")
    if imm is None:
        return (-1, -1, -999, -999)
    m = imm["modes"][0]
    # Balance recall and unambiguous incomplete rejection without collapsing recall.
    return (min(m["hits"]), sum(m["hits"]), -(m["ui46"][1] + m["ui46"][2]), -sum(m["cuts"][:2]))


@torch.inference_mode()
def export_4class_logits_npz(ver: VerifV4, precomputed: dict, cfg: dict, out_path: Path, device: str):
    """Export raw 4-class [neg, cut_ab, cut_co, full] logits on all dev streams & probes."""
    ver.eval()
    cand_cutoff = float(cfg["cand_cutoff"])

    def _run(mt_np, em_np, ax_np, zw_np):
        n = len(zw_np)
        out = np.empty((n, 4), dtype=np.float32)
        for i in range(0, n, 512):
            mt = torch.as_tensor(mt_np[i : i + 512], device=device, dtype=torch.float32)
            em = torch.as_tensor(em_np[i : i + 512], device=device, dtype=torch.float32)
            ax = torch.as_tensor(ax_np[i : i + 512], device=device, dtype=torch.float32)
            zz = torch.as_tensor(zw_np[i : i + 512], device=device, dtype=torch.float32)
            out[i : i + 512] = ver(mt, em, zz, ax).cpu().numpy()
        return out

    arrays = {}
    for c in list(PRIMARY) + list(NEG) + ["0", "-5"]:
        sc = precomputed["streams"][c]
        zw = sc["zw"]
        lg = np.full((len(zw), 4), np.nan, dtype=np.float32)
        idx = sc["sel_idx"]
        if len(idx):
            lg[idx] = _run(sc["mel_tail"], sc["emb"], sc["aux"], sc["z_sel"])
        arrays[f"{c}_zw"] = zw.astype(np.float32)
        arrays[f"{c}_lg4"] = lg
        arrays[f"{c}_live"] = sc["live"].astype(bool)

    for prefix, key in (("probe", "probes"), ("clean_cut", "clean_cuts")):
        pb = precomputed[key]
        pzw = pb["zw"]
        B, T = pzw.shape
        plg = np.full((B, T, 4), np.nan, dtype=np.float32)
        need = pzw >= cand_cutoff
        need[:, 1:] |= pzw[:, :-1] >= cand_cutoff
        bi, ti = np.nonzero(need)
        if len(bi):
            plg[bi, ti] = _run(pb["mel_tail"][bi, ti], pb["emb"][bi, ti], pb["aux"][bi, ti], pzw[bi, ti])
        arrays[f"{prefix}_zw"] = pzw.astype(np.float32)
        arrays[f"{prefix}_lg4"] = plg
        arrays[f"{prefix}_live"] = pb["live"].astype(bool)
    np.savez_compressed(out_path, **arrays)


def train_verifier_v4(
    train_split,
    dev_split,
    cfg: dict,
    base_ckpt_path: Path,
    out_dir: Path,
    *,
    authorized: bool = False,
    device: str = "cuda",
    wav_cache=None,
    deadline_monotonic: float | None = None,
) -> dict:
    if not authorized:
        raise PermissionError("GPU training requires explicit authorization.")
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Verifier v4 training must run on CUDA GPU only.")

    t0 = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True

    net, front, base_sha, _ = load_frozen_stage1(base_ckpt_path, cfg, device)
    ver = build_verifier_v4(cfg).to(device)
    n_params = sum(p.numel() for p in ver.parameters())
    print(f"Loaded frozen base ({base_sha[:12]}...) | VerifV4 params={n_params}", flush=True)

    data, mine_info = mine_verifier_v2_dataset(
        net, front, train_split, cfg, device=device, wav_cache=wav_cache
    )
    (out / "mining_summary.json").write_text(json.dumps(mine_info, indent=2), encoding="utf-8")

    # Precompute frozen BCWake dev features once (5x faster review!).
    precomputed = precompute_dev_bcwake_features(net, front, dev_split, cfg, device=device)

    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    epochs = int(tcfg.get("epochs", 60))
    bs = int(tcfg.get("batch_size", 256))
    peak_lr = float(tcfg.get("peak_lr", 0.002))
    floor_frac = float(tcfg.get("floor_fraction", 0.04))
    warm = int(tcfg.get("warmup_epochs", 4))
    ema_decay = float(tcfg.get("ema_decay", 0.990))
    mel_noise = float(tcfg.get("mel_noise_std", 0.03))
    emb_noise = float(tcfg.get("emb_noise_std", 0.02))
    review_eps = set(tcfg.get("review_epochs", [15, 30, 45, 60]))

    ema_ver = copy.deepcopy(ver).to(device)
    opt = torch.optim.AdamW(ver.parameters(), lr=peak_lr / max(1, warm), weight_decay=float(tcfg.get("weight_decay", 0.002)))

    mel_t = torch.from_numpy(data["mel_tail"]).to(device=device, dtype=torch.float32)
    emb_t = torch.from_numpy(data["emb"]).to(device=device, dtype=torch.float32)
    aux_t = torch.from_numpy(data["aux"]).to(device=device, dtype=torch.float32)
    zw_t = torch.from_numpy(data["z_wake"]).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(data["label"]).to(device=device, dtype=torch.long)
    w_t = torch.from_numpy(data["weight"]).to(device=device, dtype=torch.float32)

    n_tot = len(y_t)
    cls_idx = [np.flatnonzero(data["label"] == c) for c in range(4)]
    rng = np.random.default_rng(seed + 101)
    history = []
    reviews = []
    best_rank = None
    best_ep = None
    best_ema_sd = None
    steps_per_ep = max(40, n_tot // bs)

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}", flush=True)
            break
        if ep <= warm:
            lr = peak_lr * ep / max(1, warm)
        else:
            frac = (ep - warm) / max(1, epochs - warm)
            lr = peak_lr * (floor_frac + (1.0 - floor_frac) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        ver.train()
        acc = defaultdict(list)
        ep_t0 = time.monotonic()
        per_c = bs // 4
        for _ in range(steps_per_ep):
            parts_i = []
            for c in range(4):
                pool = cls_idx[c]
                if len(pool):
                    parts_i.append(rng.choice(pool, size=per_c, replace=len(pool) < per_c))
            idx_np = np.concatenate(parts_i)
            rng.shuffle(idx_np)
            idx = torch.from_numpy(idx_np).to(device)
            mb_mel = mel_t[idx]
            mb_emb = emb_t[idx]
            gj = float(tcfg.get("gain_jitter", 0.0))
            if gj > 0:
                mb_mel = mb_mel + (torch.rand((mb_mel.shape[0], 1, 1), device=device) * 2.0 - 1.0) * gj
            fm_w = int(tcfg.get("freq_mask_w", 0))
            fm_p = float(tcfg.get("freq_mask_p", 0.0))
            if fm_w > 0 and fm_p > 0:
                mb_mel = mb_mel.clone()
                n_m = mb_mel.shape[-1]
                for bi in range(mb_mel.shape[0]):
                    if rng.random() < fm_p:
                        w = int(rng.integers(1, fm_w + 1))
                        f0 = int(rng.integers(0, max(1, n_m - w + 1)))
                        mb_mel[bi, :, f0 : f0 + w] = 0.0
            if mel_noise > 0:
                mb_mel = mb_mel + torch.randn_like(mb_mel) * mel_noise
            if emb_noise > 0:
                mb_emb = mb_emb + torch.randn_like(mb_emb) * emb_noise
            opt.zero_grad(set_to_none=True)
            logits4 = ver(mb_mel, mb_emb, zw_t[idx], aux_t[idx])
            loss, st = objective_verifier(logits4, y_t[idx], w_t[idx], lcfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ver.parameters(), float(tcfg.get("clip", 2.0)), error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_ver.parameters(), ver.parameters(), strict=True):
                    pe.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
                for be, b in zip(ema_ver.buffers(), ver.buffers(), strict=True):
                    be.copy_(b)
            for k, v in st.items():
                acc[k].append(v)

        rec = {
            "epoch": ep,
            "lr": lr,
            "seconds": round(time.monotonic() - ep_t0, 2),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        history.append(rec)
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if ep == 1 or ep % 5 == 0 or ep in review_eps:
            m = rec["metrics"]
            print(
                f"V4VER EP {ep:02d}/{epochs} ({rec['seconds']:.1f}s) lr={lr:.5f} "
                f"loss={m['loss']:.3f} ce={m['ce']:.3f} mrg={m['margin']:.3f}",
                flush=True,
            )

        if ep in review_eps:
            ck = out / f"ver_epoch_{ep:02d}.pt"
            torch.save(
                {"ver": ver.state_dict(), "ema_ver": ema_ver.state_dict(), "epoch": ep, "cfg": cfg, "base_sha256": base_sha},
                ck,
            )
            ck.with_suffix(".sha256").write_text(digest(ck))

            ev_ver = copy.deepcopy(ema_ver).eval()
            scored = score_precomputed_dev(precomputed, ev_ver, cfg, device=device)
            rep = evaluate_verifier_dev(net, front, ev_ver, dev_split, cfg, device=device, precomputed=scored)
            (out / f"dev_ver_{ep:02d}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            if bool(tcfg.get("save_all_review_npz", False)):
                export_4class_logits_npz(ev_ver, precomputed, cfg, out / f"ver_v4_logits_ep{ep:02d}.npz", device)
            imm = rep.get("best_imm_fa_le_1")
            ext = rep.get("best_ext1_fa_le_1")
            both = rep.get("best_imm_both_fa1_cuts1")
            cs = rep.get("details_at_imm_fa1", {}).get("clean_start_aligned_cuts103")
            print(
                f"V4VER REVIEW ep={ep} oracle={rep['oracle_pre_supp']} | "
                f"IMM FA<=1: {None if not imm else (imm['tau'], imm['modes'][0]['hits'], imm['modes'][0]['fa'], imm['modes'][0]['cuts'][:2], imm['modes'][0]['ui46'])} | "
                f"clean103={cs} | "
                f"IMM BOTH: {None if not both else (both['tau'], both['modes'][0]['hits'], both['modes'][0]['cuts'][:2])} | "
                f"EXT1: {None if not ext else (ext['tau_lo'], ext['tau_hi'], ext['modes'][0]['hits'], ext['modes'][0]['cuts'][:2], ext['modes'][0]['ui46'])}",
                flush=True,
            )
            rk = _rank_key_v4(rep)
            if best_rank is None or rk > best_rank:
                best_rank = rk
                best_ep = ep
                best_ema_sd = {k: v.detach().cpu().clone() for k, v in ev_ver.state_dict().items()}
                export_4class_logits_npz(ev_ver, precomputed, cfg, out / "ver_v4_logits_best.npz", device)
            reviews.append({
                "epoch": ep,
                "best_imm_fa_le_1": imm,
                "best_imm_both_fa1_cuts1": both,
                "best_ext1_fa_le_1": ext,
                "clean_start_aligned_cuts103": cs,
            })

    _ = accept_score
    status = {
        "name": cfg.get("name"),
        "state": "completed",
        "base_checkpoint_sha256": base_sha,
        "verifier_params": n_params,
        "best_epoch": best_ep,
        "mining": mine_info,
        "reviews": reviews,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    if best_ema_sd is not None:
        ck_best = out / "ver_best.pt"
        torch.save({"ema_ver": best_ema_sd, "epoch": best_ep, "cfg": cfg, "base_sha256": base_sha}, ck_best)
        ck_best.with_suffix(".sha256").write_text(digest(ck_best))
    return status
