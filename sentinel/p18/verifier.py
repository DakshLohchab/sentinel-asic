"""Phase 1.8 Conditional Endpoint Verifier (V_4k_mel24_aux38) on raw pre_supp candidates.

Key design guarantees:
- Frozen Stage 1 BCWake + frozen FrontV2 (SHA-256 verified, zero refitting).
- Never sits behind a latching Decoder: inspects every raw un-suppressed candidate
  z_wake >= cand_cutoff; latches Decoder ONLY on verifier accept; reject NEVER
  synthesizes low evidence to rearm.
- Bounded ext1 mode: at most 1 deferred observation (max_ext_streak <= 1) even if
  G4b_fixed sleeps at t+1 (reserved tick charged explicitly in duty & queue service).
- Train-only mining: positives (incl. premature ticks labeled neg), 50% clean
  start-aligned (post-divergence ticks only!) + 50% end-aligned p14-style cuts,
  and continuous W1/W2/W3 chatter hard negatives. Zero dev/cal/test leakage.
"""

import copy
import json
import math
import random
import time
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sentinel.data import BACKGROUND
from sentinel.download import digest
from sentinel.p11.bench import bounds, circular, tapered
from sentinel.p13.data import component, encode, rms, scene
from sentinel.p14.core import TARGET
from sentinel.p14.fragments import cases
from sentinel.p17.decode import FIRST, STEP, matches
from sentinel.p17.evaluate import MODES, NEG, PRIMARY
from sentinel.p17.model import activity
from sentinel.p17.scenes import LAST_OTHER, N

from .arch import RING_FRAMES, BCWake
from .front import FrontV2
from .scenes import KINDS
from .train import build_p18_net

# Verifier class indices
CLS_NEG = 0
CLS_CUT_AB = 1
CLS_CUT_CO = 2
CLS_FULL = 3


def aux_margin_max(aux_logits: torch.Tensor, target_idx: int = TARGET) -> torch.Tensor:
    """Compute z_marvin - max_{k != target_idx}(z_k) with zero exp/LUT."""
    if target_idx == 0:
        others = aux_logits[..., 1:]
    elif target_idx == aux_logits.shape[-1] - 1:
        others = aux_logits[..., :-1]
    else:
        others = torch.cat((aux_logits[..., :target_idx], aux_logits[..., target_idx + 1 :]), dim=-1)
    return aux_logits[..., target_idx] - others.max(dim=-1).values


def accept_score(logits4: torch.Tensor) -> torch.Tensor:
    """Scalar verifier accept evidence: logit_full - logsumexp(neg, cut_ab, cut_co)."""
    return logits4[..., CLS_FULL] - torch.logsumexp(logits4[..., :CLS_FULL], dim=-1)


class VerifV1(nn.Module):
    """Compact causal temporal endpoint verifier (~4.7k train / ~4.6k folded params)."""

    def __init__(
        self,
        *,
        mel_frames: int = 24,
        channels: int = 24,
        emb_dim: int = 56,
        emb_proj_dim: int = 8,
        n_taps: int = 4,
        aux_dim: int = 35,
        aux_proj_dim: int = 16,
        hidden_dim: int = 20,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.mel_frames = int(mel_frames)
        self.channels = int(channels)
        self.emb_dim = int(emb_dim)
        self.emb_proj_dim = int(emb_proj_dim)
        self.n_taps = int(n_taps)
        self.aux_dim = int(aux_dim)
        self.aux_proj_dim = int(aux_proj_dim)
        self.hidden_dim = int(hidden_dim)

        self.dw1 = nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1, groups=32, bias=False)
        self.pw1 = nn.Conv1d(32, self.channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(self.channels)

        self.dw2 = nn.Conv1d(self.channels, self.channels, kernel_size=3, stride=2, padding=1, groups=self.channels, bias=False)
        self.pw2 = nn.Conv1d(self.channels, self.channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm1d(self.channels)

        self.emb_proj = nn.Linear(self.emb_dim, self.emb_proj_dim, bias=False)
        self.emb_bn = nn.BatchNorm1d(self.emb_proj_dim)

        self.aux_proj = nn.Linear(self.aux_dim, self.aux_proj_dim, bias=False)
        self.aux_bn = nn.BatchNorm1d(self.aux_proj_dim)

        in_dim = 2 * self.channels + self.n_taps * self.emb_proj_dim + self.aux_proj_dim + 2
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.drop = nn.Dropout(p=float(dropout)) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(self.hidden_dim, 4)

    def forward(self, mel_tail, ordered_emb, z_wake, aux_raw, margin_max=None):
        # mel_tail: (B, F_t, 32) or (B, 1, F_t, 32)
        if mel_tail.ndim == 4:
            mel_tail = mel_tail.squeeze(1)
        x = mel_tail.transpose(1, 2)  # (B, 32, F_t)
        x = F.relu(self.bn1(self.pw1(self.dw1(x))))
        x = F.relu(self.bn2(self.pw2(self.dw2(x))))
        m_feat = torch.cat((x.mean(dim=-1), x[..., -1]), dim=-1)  # (B, 2C)

        b, nt, d = ordered_emb.shape
        e = self.emb_proj(ordered_emb.reshape(b * nt, d))
        e = F.relu(self.emb_bn(e)).view(b, nt * self.emb_proj_dim)

        a = F.relu(self.aux_bn(self.aux_proj(aux_raw)))  # (B, D_aux)

        if margin_max is None:
            margin_max = aux_margin_max(aux_raw)
        scalars = torch.stack((z_wake.reshape(b), margin_max.reshape(b)), dim=-1)

        h = torch.cat((m_feat, e, a, scalars), dim=-1)
        h = self.drop(F.relu(self.fc1(h)))
        return self.fc2(h)


def build_verifier(cfg: dict) -> VerifV1:
    vc = cfg["verifier"]
    return VerifV1(
        mel_frames=int(vc.get("mel_frames", 24)),
        channels=int(vc.get("channels", 24)),
        emb_proj_dim=int(vc.get("emb_proj_dim", 8)),
        aux_dim=int(vc.get("aux_dim", 35)),
        aux_proj_dim=int(vc.get("aux_proj_dim", 16)),
        hidden_dim=int(vc.get("hidden_dim", 20)),
        dropout=float(vc.get("dropout", 0.10)),
    )


def load_frozen_stage1(ckpt_path: Path, cfg: dict, device: str, *, expected_sha: str | None = None):
    ckpt_path = Path(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = expected_sha or cfg.get("base_checkpoint_sha256")
    if "source_ckpt_sha256" in state:
        actual_sha = str(state["source_ckpt_sha256"])
        if exp and actual_sha != exp:
            raise ValueError(f"Base checkpoint source SHA-256 mismatch: {actual_sha} != {exp}")
    else:
        actual_sha = digest(ckpt_path)
        if exp and actual_sha != exp:
            raise ValueError(f"Base checkpoint SHA-256 mismatch: {actual_sha} != {exp}")
        if ckpt_path.with_suffix(".sha256").is_file():
            side = ckpt_path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
            if actual_sha != side:
                raise ValueError(f"Base checkpoint sidecar mismatch: {actual_sha} != {side}")

    if state.get("ema_net") is None:
        raise ValueError("Base checkpoint missing ema_net")
    net = build_p18_net(cfg).to(device)
    net.load_state_dict(state["ema_net"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    front = FrontV2(power_floor=float(cfg["frontend"].get("power_floor", 1e-6))).to(device)
    front.load_state_dict(state["front"], strict=True)
    front.eval()
    for p in front.parameters():
        p.requires_grad_(False)
    return net, front, actual_sha, state.get("front_stats", {})


@torch.inference_mode()
def extract_tick_features_batch(
    net: BCWake,
    front: FrontV2,
    pcm_batch: np.ndarray,
    *,
    mel_frames: int = 24,
    tick_indices: list[np.ndarray] | None = None,
    device: str = "cuda",
):
    """Run frozen BCWake dense over (B, L) PCM and return causal features per tick.

    Returns dict of arrays: z_wake (B, T), emb (B, T, 4, 56), aux (B, T, 35),
    and optionally packed selected tick tensors if tick_indices is supplied.
    """
    ring_offset = (RING_FRAMES - net.rf_frames) * 256
    pcm_t = torch.as_tensor(pcm_batch[:, ring_offset:], device=device, dtype=torch.float32)
    mel = front(pcm_t)  # (B, T_mel, 32)
    h = net.encode(mel[:, None])  # (B, T_out, 56)
    ordered, _ = net.ticks_from_emb(h)  # (B, T, 224)
    z_wake = net.wake(ordered).squeeze(-1)  # (B, T)
    B, T = z_wake.shape
    emb4 = ordered.view(B, T, net.n_taps, net.c_out)
    aux = net.head(emb4.mean(dim=-2))  # (B, T, n_classes)

    if tick_indices is None:
        mel_tails = torch.stack(
            [
                mel[:, (net.rf_frames - 1 + 8 * i) - mel_frames + 1 : (net.rf_frames - 1 + 8 * i) + 1, :]
                for i in range(T)
            ],
            dim=1,
        )  # (B, T, F_t, 32)
        return {
            "z_wake": z_wake.cpu().numpy(),
            "emb": emb4.cpu().numpy(),
            "aux": aux.cpu().numpy(),
            "mel_tail": mel_tails.cpu().numpy(),
        }

    # Gather only requested candidate ticks (saves massive RAM during mining!)
    mels_sel, embs_sel, aux_sel, zw_sel = [], [], [], []
    for b_i, idxs in enumerate(tick_indices):
        if len(idxs) == 0:
            continue
        idx_t = torch.as_tensor(idxs, device=device, dtype=torch.long)
        zw_sel.append(z_wake[b_i, idx_t].cpu().numpy())
        embs_sel.append(emb4[b_i, idx_t].cpu().numpy())
        aux_sel.append(aux[b_i, idx_t].cpu().numpy())
        ends_m = (net.rf_frames - 1) + 8 * idxs
        m_list = [mel[b_i, e - mel_frames + 1 : e + 1, :] for e in ends_m]
        mels_sel.append(torch.stack(m_list, dim=0).cpu().numpy())
    if not zw_sel:
        return None
    return {
        "z_wake": np.concatenate(zw_sel, axis=0),
        "emb": np.concatenate(embs_sel, axis=0),
        "aux": np.concatenate(aux_sel, axis=0),
        "mel_tail": np.concatenate(mels_sel, axis=0),
    }


@torch.inference_mode()
def score_stream_with_verifier(
    net: BCWake,
    front: FrontV2,
    ver: VerifV1,
    chunks: list[np.ndarray],
    *,
    mel_frames: int = 24,
    cand_cutoff: float = -1.500,
    batch_ticks: int = 256,
    device: str = "cuda",
):
    """Score a continuous stream (chunks) with frozen BCWake + VerifV1 on all raw candidates."""
    x = np.concatenate(chunks)
    n_ticks = max(0, 1 + (len(x) - FIRST) // STEP)
    if n_ticks == 0:
        return np.empty(0, "f"), np.empty(0, "f")
    ring_offset = (RING_FRAMES - net.rf_frames) * 256
    pcm_end = FIRST + (n_ticks - 1) * STEP
    # Chunk long 1-hour streams in 1-minute overlapping windows for bounded GPU VRAM.
    chunk_ticks = 468  # ~60 s per slice
    zw_all, sv_all = [], []
    for t0 in range(0, n_ticks, chunk_ticks):
        t1 = min(n_ticks, t0 + chunk_ticks)
        s0 = ring_offset + t0 * STEP
        s1 = FIRST + (t1 - 1) * STEP
        seg = torch.as_tensor(x[s0:s1][None], device=device, dtype=torch.float32)
        mel = front(seg)  # (1, T_mel, 32)
        h = net.encode(mel[:, None])
        ordered, _ = net.ticks_from_emb(h)
        zw = net.wake(ordered).squeeze(-1)[0]  # (n_local,)
        n_loc = zw.shape[0]
        zw_np = zw.cpu().numpy()
        sv_np = np.full(n_loc, -np.inf, dtype=np.float32)
        # Evaluate verifier on candidates AND t+1 ticks right after candidates (for ext1).
        cands = zw_np >= cand_cutoff
        if cands.any():
            need = cands.copy()
            need[1:] |= cands[:-1]
            # Also handle boundary tick from previous chunk if needed (rare; mark safe below).
            idxs = np.flatnonzero(need)
            emb4 = ordered[0].view(n_loc, net.n_taps, net.c_out)
            aux = net.head(emb4.mean(dim=-2))
            for k0 in range(0, len(idxs), batch_ticks):
                sub = idxs[k0 : k0 + batch_ticks]
                st = torch.as_tensor(sub, device=device, dtype=torch.long)
                ends_m = (net.rf_frames - 1) + 8 * sub
                mt = torch.stack([mel[0, e - mel_frames + 1 : e + 1, :] for e in ends_m], dim=0)
                logits4 = ver(mt, emb4[st], zw[st], aux[st])
                sv_np[sub] = accept_score(logits4).cpu().numpy()
        zw_all.append(zw_np)
        sv_all.append(sv_np)
    # Handle cross-chunk ext1 tick if previous chunk ended on a candidate.
    zw_cat = np.concatenate(zw_all)
    sv_cat = np.concatenate(sv_all)
    missing = np.flatnonzero((np.r_[False, zw_cat[:-1] >= cand_cutoff]) & ~np.isfinite(sv_cat))
    if len(missing):
        for i in missing:
            s0 = ring_offset + int(i) * STEP
            s1 = FIRST + int(i) * STEP
            seg = torch.as_tensor(x[s0:s1][None], device=device, dtype=torch.float32)
            mel = front(seg)
            h = net.encode(mel[:, None])
            ordered, _ = net.ticks_from_emb(h)
            zw = net.wake(ordered).squeeze(-1)[0, 0]
            emb4 = ordered[0, 0].view(1, net.n_taps, net.c_out)
            aux = net.head(emb4.mean(dim=-2))
            mt = mel[0, -mel_frames:, :][None]
            sv_cat[i] = float(accept_score(ver(mt, emb4, zw[None], aux))[0].item())
    # Sanity check against pcm_end
    _ = pcm_end
    return zw_cat, sv_cat


def decode_verifier_stream(
    z_wake: np.ndarray,
    s_ver: np.ndarray,
    live: np.ndarray,
    *,
    cand_cutoff: float,
    tau_acc: float,
    tau_lo: float | None = None,
    tau_hi: float | None = None,
    ext1: bool = False,
    ext_combine: str = "mean",
    gated: bool = True,
):
    """Exact causal verifier FSM (no latching behind Decoder, zero synthetic rearm).

    When ext1=False (immediate), fires iff s_ver[i] >= tau_acc on armed candidate ticks.
    When ext1=True, uncertain ticks in [tau_lo, tau_hi) reserve exactly one next tick
    (t+1, even if G4b sleeps!), clearing pending_ext unconditionally at t+1 so
    max_ext_streak <= 1 and infinite loops are structurally impossible.
    """
    n = len(z_wake)
    active = live if gated else np.ones(n, dtype=bool)
    hi = tau_acc if tau_hi is None else tau_hi
    lo = tau_acc if tau_lo is None else tau_lo

    armed = True
    last_wake = -100
    pending_ext = False
    ext_score = 0.0
    wakes = []
    reserved_ticks = []
    ver_calls_per_tick = np.zeros(n, dtype=np.int32)
    ext_triggered = ext_accepted = ext_rejected = b2b_dual = 0
    max_ext_streak = 0

    for i in range(n):
        reserved = pending_ext
        if reserved and not active[i]:
            reserved_ticks.append(i)
        if not active[i] and not reserved:
            continue

        elapsed = i - last_wake
        emitted_this_tick = False
        just_resolved_ext = False

        # Step 1: Resolve pending ext1 unconditionally (guarantees max_ext_streak <= 1).
        if pending_ext:
            pending_ext = False
            just_resolved_ext = True
            sv_i = float(s_ver[i])
            if not math.isfinite(sv_i):
                raise ValueError(f"Missing verifier score on reserved ext1 tick {i}")
            ver_calls_per_tick[i] += 1
            comb = sv_i if ext_combine == "latest" else 0.5 * (ext_score + sv_i)
            if armed and elapsed >= 2 and comb >= tau_acc:
                wakes.append(i)
                last_wake = i
                armed = False
                emitted_this_tick = True
                ext_accepted += 1
            else:
                # Reject NEVER synthesizes low evidence to rearm!
                ext_rejected += 1
            if z_wake[i] >= cand_cutoff and not emitted_this_tick:
                b2b_dual += 1

        # Step 2: Rearm ONLY on naturally observed low wake score or 20-tick timeout.
        if elapsed >= 20 or float(z_wake[i]) < cand_cutoff:
            armed = True

        # Step 3: Evaluate fresh un-suppressed candidate (z_wake >= cand_cutoff).
        if not emitted_this_tick and float(z_wake[i]) >= cand_cutoff and armed and elapsed >= 2:
            sv_i = float(s_ver[i])
            if not math.isfinite(sv_i):
                raise ValueError(f"Missing verifier score on candidate tick {i}")
            ver_calls_per_tick[i] += 1
            if not ext1:
                if sv_i >= tau_acc:
                    wakes.append(i)
                    last_wake = i
                    armed = False
            else:
                if sv_i >= hi:
                    wakes.append(i)
                    last_wake = i
                    armed = False
                elif sv_i >= lo and not just_resolved_ext and i + 1 < n:
                    pending_ext = True
                    ext_score = sv_i
                    ext_triggered += 1
                    max_ext_streak = max(max_ext_streak, 1)
                # Else reject (leaves `armed` untouched; zero synthetic rearm!)

    return wakes, {
        "reserved_ticks": reserved_ticks,
        "n_reserved": len(reserved_ticks),
        "ver_calls": int(ver_calls_per_tick.sum()),
        "ver_calls_per_tick": ver_calls_per_tick,
        "ext_triggered": ext_triggered,
        "ext_accepted": ext_accepted,
        "ext_rejected": ext_rejected,
        "b2b_dual": b2b_dual,
        "max_ext_streak": max_ext_streak,
        "rearm_synthesized": 0,
    }


def model_queue_service(active_mask: np.ndarray, ver_calls_per_tick: np.ndarray, reserved_ticks: list[int], hw_cfg: dict, profile: str = "opt2a"):
    """Analytical queue simulation charging reserved ticks + exact verifier calls."""
    if profile == "opt2a":
        cold_c = int(hw_cfg["opt2a_base_cold_cycles"])
        warm_c = int(hw_cfg["opt2a_base_warm_cycles"])
        ver_c = int(hw_cfg["opt2a_ver_cycles"])
        clk = int(hw_cfg["opt2a_clock_hz"])
    else:
        cold_c = int(hw_cfg["opt2c_base_cold_cycles"])
        warm_c = int(hw_cfg["opt2c_base_warm_cycles"])
        ver_c = int(hw_cfg["opt2c_ver_cycles"])
        clk = int(hw_cfg["opt2c_clock_hz"])
    period = clk * STEP // 16000
    cps = clk // 16000

    obs = active_mask.copy()
    if reserved_ticks:
        obs[np.asarray(reserved_ticks, dtype=np.int64)] = True
    idx = np.flatnonzero(obs)
    queue = []
    drops = late = backlog = max_q = 0
    max_svc = 0
    prev = -2
    for i in idx:
        arrival = (FIRST + int(i) * STEP) * cps
        queue = [t for t in queue if t > arrival]
        if len(queue) >= 2:
            drops += 1
            prev = -2
            continue
        is_cold = (i != prev + 1)
        svc = (cold_c if is_cold else warm_c) + int(ver_calls_per_tick[i]) * ver_c
        start = queue[-1] if queue else arrival
        finish = start + svc
        queue.append(finish)
        max_q = max(max_q, len(queue))
        max_svc = max(max_svc, finish - arrival)
        late += int(finish - arrival > period)
        backlog = max(backlog, start - arrival)
        prev = int(i)
    return {
        "drops": drops,
        "late": late,
        "max_queue": max_q,
        "max_service_ms": round(max_svc * 1000.0 / clk, 3),
        "deadline_ms": 128.0,
        "duty_with_reserved": float(obs.mean()),
    }


def _build_train_speaker_pools(train_split):
    all_paths = sorted(p for grp in train_split.words for p in grp)
    ref = json.loads(Path("results/phase1_3/partitions.json").read_text(encoding="utf-8"))["train"]
    if (
        not set(train_split.noise) <= set(BACKGROUND["train"])
        or sha256("\n".join(all_paths).encode("utf-8")).hexdigest() != ref["files_sha"]
    ):
        raise ValueError("Verifier mining allows verified train partition ONLY")
    yes = [p for p in all_paths if p.startswith("marvin/")]
    no = [p for p in all_paths if not p.startswith("marvin/")]
    return yes, no


def mine_verifier_dataset(
    net: BCWake,
    front: FrontV2,
    train_split,
    cfg: dict,
    *,
    wav_cache: dict | None = None,
    device: str = "cuda",
):
    """Mine real Stage-1 pre_supp candidates exclusively from train partition."""
    t0 = time.monotonic()
    mcfg = cfg["mining"]
    cand_cutoff = float(cfg["cand_cutoff"])
    mel_frames = int(cfg["verifier"]["mel_frames"])
    rng = np.random.default_rng(int(cfg["seed"]) + 909)
    yes, no = _build_train_speaker_pools(train_split)
    tapes = [circular(x) for x in train_split.noise.values()]
    tapes_norm = [x / max(1e-9, rms(x)) for x in tapes]
    noise_names = list(train_split.noise)

    def read(path):
        if wav_cache is not None and path in wav_cache:
            return wav_cache[path]
        return train_split.read(path, 16000)

    def rand_bed(snr):
        if snr == "clean":
            return np.zeros(N, dtype=np.float64)
        idx = int(rng.integers(len(noise_names)))
        src = train_split.noise[noise_names[idx]]
        st = int(rng.integers(len(src) - N + 1))
        seg = src[st : st + N].astype(np.float64)
        return seg * (0.012 * 10 ** rng.uniform(-0.3, 0.3) / max(1e-9, rms(seg)))

    feat_buf = {"mel_tail": [], "emb": [], "aux": [], "z_wake": [], "label": [], "weight": [], "is_faint": []}
    counts = Counter()

    def push(feats, labels_arr, weights_arr, faint_arr=None):
        if feats is None or len(labels_arr) == 0:
            return
        feat_buf["mel_tail"].append(feats["mel_tail"].astype(np.float16))
        feat_buf["emb"].append(feats["emb"].astype(np.float16))
        feat_buf["aux"].append(feats["aux"].astype(np.float16))
        feat_buf["z_wake"].append(feats["z_wake"].astype(np.float32))
        feat_buf["label"].append(labels_arr.astype(np.int64))
        feat_buf["weight"].append(weights_arr.astype(np.float32))
        if faint_arr is None:
            faint_arr = np.zeros(len(labels_arr), dtype=np.bool_)
        feat_buf["is_faint"].append(faint_arr.astype(np.bool_))

    # 1. Positives + premature ticks on full streams
    n_pos = int(mcfg.get("n_pos_streams", 8000))
    conds = mcfg["conditions"]
    probs = mcfg["probabilities"]
    bs = 64
    for b0 in range(0, n_pos, bs):
        cur_bs = min(bs, n_pos - b0)
        pcms = np.zeros((cur_bs, N), dtype=np.float32)
        ends_list = []
        for j in range(cur_bs):
            snr = str(rng.choice(conds, p=probs))
            bed = rand_bed(snr)
            mix = bed.copy()
            kind = KINDS[(b0 + j) % len(KINDS)]
            p_m = yes[int(rng.integers(len(yes)))]
            x = tapered(read(p_m))
            a, b = bounds(x)
            end = int(rng.integers(FIRST, 40961))
            onset = end - (b - a)
            if kind in ("interrupt", "fragment", "overlap"):
                p_o = no[int(rng.integers(len(no)))]
                ox = tapered(read(p_o))
                oa, ob = bounds(ox)
                if kind == "fragment":
                    ob = oa + max(400, (ob - oa) // 2)
                if kind == "overlap":
                    past = int(rng.integers(0, int(mcfg.get("overlap_past_max", 4800)) + 1)) if rng.random() < 0.5 else -320
                    oe = min(LAST_OTHER, max(6400, end + past))
                else:
                    oe = max(6400, min(LAST_OTHER, end - 960, onset + 1280))
                os_ = max(0, oe - (ob - oa))
                od = min(ob - oa, LAST_OTHER - os_)
                if od > 80:
                    sp = tapered(ox[oa : oa + od])
                    fac = float(10 ** rng.uniform(-0.3, 0.3)) if snr == "clean" else float(10 ** (float(snr) / 20) * rms(bed[os_ : os_ + od]) / max(1e-10, rms(sp)))
                    mix[os_ : os_ + od] += fac * sp
            if kind == "transient":
                t_tr = max(0, onset - 3200)
                mix[t_tr : t_tr + 3200] += rng.normal(0, 0.06, 3200) * np.hanning(3200)
            if rng.random() < 0.30 and end <= LAST_OTHER - 4800:
                p_f = no[int(rng.integers(len(no)))]
                fx = tapered(read(p_f))
                fa, fb = bounds(fx)
                fd = min(fb - fa, LAST_OTHER - end)
                if fd > 80:
                    sp = tapered(fx[fa : fa + fd])
                    fac = float(10 ** rng.uniform(-0.3, 0.3)) if snr == "clean" else float(10 ** (float(snr) / 20) * rms(bed[end : end + fd]) / max(1e-10, rms(sp)))
                    mix[end : end + fd] += fac * sp
            off = end - b
            src0 = max(0, -off)
            dst0 = max(0, off)
            nw = np.pad(bed[dst0 : dst0 + 16000], (src0, max(0, 16000 - src0 - min(16000 - src0, N - dst0))))[:16000]
            y, _, _, _ = component(x, nw, snr, float(10 ** rng.uniform(-0.3, 0.3)))
            nt = min(len(y) - src0, N - dst0)
            mix[dst0 : dst0 + nt] += y[src0 : src0 + nt]
            sc = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
            pcms[j] = encode(mix, Counter(), "p", sc)
            ends_list.append(end)

        raw = extract_tick_features_batch(net, front, pcms, mel_frames=mel_frames, device=device)
        sel_idx, lbls, wts = [], [], []
        for j, end in enumerate(ends_list):
            zw = raw["z_wake"][j]
            times = FIRST + STEP * np.arange(len(zw))
            delay = times - end
            cand = zw >= cand_cutoff
            pos_m = cand & (delay >= 0) & (delay <= 3 * STEP)
            neg_m = cand & ((delay < -STEP) | (delay > 4 * STEP))
            idx_j = np.flatnonzero(pos_m | neg_m)
            sel_idx.append(idx_j)
            for idx in idx_j:
                if pos_m[idx]:
                    lbls.append(CLS_FULL)
                    wts.append(1.0)
                    counts["pos_full"] += 1
                else:
                    lbls.append(CLS_NEG)
                    wts.append(1.0)
                    counts["pos_prem_or_far_neg"] += 1
        if lbls:
            # Slice gathered features cleanly without re-running BCWake
            m_l, e_l, a_l, z_l = [], [], [], []
            for j, idx_j in enumerate(sel_idx):
                if len(idx_j):
                    m_l.append(raw["mel_tail"][j, idx_j])
                    e_l.append(raw["emb"][j, idx_j])
                    a_l.append(raw["aux"][j, idx_j])
                    z_l.append(raw["z_wake"][j, idx_j])
            push(
                {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": np.concatenate(z_l)},
                np.asarray(lbls),
                np.asarray(wts),
            )

    # 2. Paired continuous-bed cuts (50% clean start-aligned, 50% end-aligned p14-style)
    n_pairs = int(mcfg.get("n_cut_pairs", 4000))
    cut_lo = int(mcfg.get("cut_min_samples", 1600))
    cut_hi = int(mcfg.get("cut_max_samples", 4000))
    faint_thr = float(mcfg.get("faint_rms_threshold", 0.012))
    faint_w = float(mcfg.get("faint_sample_weight", 0.35))
    start_p = float(mcfg.get("start_aligned_prob", 0.50))
    fade_p = float(mcfg.get("fade80_prob", 0.50))
    fg_lo, fg_hi = mcfg.get("speech_follower_range", [0.30, 0.80])

    for b0 in range(0, n_pairs, bs // 2):
        cur_p = min(bs // 2, n_pairs - b0)
        pcms = np.zeros((cur_p * 2, N), dtype=np.float32)
        meta_p = []
        for j in range(cur_p):
            p_m = yes[int(rng.integers(len(yes)))]
            x_raw = read(p_m)
            a, b = bounds(x_raw)
            cut_len = int(rng.integers(cut_lo, cut_hi + 1))
            cut_idx = max(0, b - cut_len)
            rem = max(0, cut_idx - a)
            rrms = float(rms(x_raw[cut_idx:b])) if cut_idx < b else 0.0
            is_faint = rrms < faint_thr
            ctx = ("silence", "noise", "speech")[(b0 + j) % 3]
            start_aligned = rng.random() < start_p
            do_fade = rng.random() < fade_p
            lvl = float(10 ** rng.uniform(-0.3, 0.3))

            base = rand_bed("noise") if ctx == "noise" else np.zeros(N, dtype=np.float64)
            stop = 16000 + int(rng.integers(-1024, 1024)) + b
            stop = max(FIRST + 256, min(32768, stop))
            cut_pos = (stop - b + cut_idx) if start_aligned else stop

            talk_gain = float(rng.uniform(float(fg_lo), float(fg_hi)))
            if ctx == "speech":
                p_o = no[int(rng.integers(len(no)))]
                tk = read(p_o)
                ta = bounds(tk)[0]
                tk = tk[ta:].copy()
                if len(tk) >= 80:
                    tk[:80] *= np.linspace(0, 1, 80)
                base_f = base.copy()
                base_c = base.copy()
                nf = min(len(tk), N - stop)
                base_f[stop : stop + nf] += tk[:nf] * talk_gain
                nc = min(len(tk), N - cut_pos)
                base_c[cut_pos : cut_pos + nc] += tk[:nc] * talk_gain
            else:
                base_f = base.copy()
                base_c = base.copy()

            seg_f = x_raw[:b].copy()
            if do_fade and len(seg_f):
                fd = min(80, len(seg_f))
                seg_f[-fd:] *= np.linspace(1, 0, fd)
            sf = stop - b
            if sf < 0:
                seg_f = seg_f[-sf:]
                sf = 0
            ef = min(N, sf + len(seg_f))
            base_f[sf:ef] += seg_f[: ef - sf] * lvl

            seg_c = x_raw[:cut_idx].copy()
            if do_fade and len(seg_c):
                fd = min(80, len(seg_c))
                seg_c[-fd:] *= np.linspace(1, 0, fd)
            sc_i = cut_pos - cut_idx
            if sc_i < 0:
                seg_c = seg_c[-sc_i:]
                sc_i = 0
            ec_i = min(N, sc_i + len(seg_c))
            base_c[sc_i:ec_i] += seg_c[: ec_i - sc_i] * lvl

            gain = min(1.0, 0.98 / max(1e-12, float(np.abs(base_f).max()), float(np.abs(base_c).max())))
            pcms[2 * j] = encode(base_f, Counter(), "f", gain)
            pcms[2 * j + 1] = encode(base_c, Counter(), "c", gain)
            meta_p.append((stop, cut_pos, ctx, start_aligned, is_faint, rem))

        raw = extract_tick_features_batch(net, front, pcms, mel_frames=mel_frames, device=device)
        m_l, e_l, a_l, z_l, lbls, wts, fts = [], [], [], [], [], [], []
        for j, (stop, cut_pos, ctx, start_aligned, is_faint, _rem) in enumerate(meta_p):
            times = FIRST + STEP * np.arange(raw["z_wake"].shape[1])
            # Full twin
            zw_f = raw["z_wake"][2 * j]
            pf = np.flatnonzero((zw_f >= cand_cutoff) & (times >= stop) & (times <= stop + 3 * STEP))
            if len(pf):
                m_l.append(raw["mel_tail"][2 * j, pf])
                e_l.append(raw["emb"][2 * j, pf])
                a_l.append(raw["aux"][2 * j, pf])
                z_l.append(zw_f[pf])
                lbls.extend([CLS_FULL] * len(pf))
                wts.extend([1.0] * len(pf))
                fts.extend([False] * len(pf))
                counts["pair_full"] += len(pf)
            # Cut twin — skip pre-divergence ticks on start-aligned pairs (bit-identical prefix!)
            zw_c = raw["z_wake"][2 * j + 1]
            after_div = (times > cut_pos) if start_aligned else (times >= cut_pos - 256)
            pc = np.flatnonzero((zw_c >= cand_cutoff) & after_div)
            if len(pc):
                c_lbl = CLS_CUT_CO if ctx == "speech" else CLS_CUT_AB
                w_val = faint_w if is_faint else 1.0
                m_l.append(raw["mel_tail"][2 * j + 1, pc])
                e_l.append(raw["emb"][2 * j + 1, pc])
                a_l.append(raw["aux"][2 * j + 1, pc])
                z_l.append(zw_c[pc])
                lbls.extend([c_lbl] * len(pc))
                wts.extend([w_val] * len(pc))
                fts.extend([is_faint] * len(pc))
                counts["pair_cut_co" if ctx == "speech" else "pair_cut_ab"] += len(pc)
        if lbls:
            push(
                {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": np.concatenate(z_l)},
                np.asarray(lbls),
                np.asarray(wts),
                np.asarray(fts),
            )

    # 3. Continuous W1/W2/W3-style chatter hard negatives (real Stage-1 pre_supp false candidates!)
    n_min = int(mcfg.get("n_neg_minutes", 420))
    neg_conds = mcfg.get("neg_conditions", ["clean", "20", "10", "0", "-5"])
    neg_probs = mcfg.get("neg_probabilities", [0.10, 0.25, 0.25, 0.20, 0.20])
    max_neg_ticks = int(mcfg.get("max_neg_ticks", 16000))
    max_rep = int(mcfg.get("max_neg_source_repeats", 3))
    neg_uses = Counter()
    no_perm = rng.permutation(no).tolist()
    no_cur = 0

    def next_no():
        nonlocal no_cur, no_perm
        for _ in range(128):
            if no_cur >= len(no_perm):
                no_perm = rng.permutation(no).tolist()
                no_cur = 0
            p = no_perm[no_cur]
            no_cur += 1
            if neg_uses[p] < max_rep:
                neg_uses[p] += 1
                return p
        p = no[int(rng.integers(len(no)))]
        neg_uses[p] += 1
        return p

    neg_collected = 0
    minute_len = 60 * 16000
    chunk_bs = 4
    for m0 in range(0, n_min, chunk_bs):
        if neg_collected >= max_neg_ticks:
            break
        cur_m = min(chunk_bs, n_min - m0)
        # Render 1-min W3-like / W2-like chatter with train noise beds
        batch_min = np.zeros((cur_m, minute_len), dtype=np.float32)
        for j in range(cur_m):
            snr = str(rng.choice(neg_conds, p=neg_probs))
            if snr == "clean":
                bed_m = np.zeros(minute_len, dtype=np.float64)
            else:
                k_m = m0 + j
                bed_m = sum(
                    np.take(t, np.arange(k_m * minute_len, (k_m + 1) * minute_len), mode="wrap")
                    for t in tapes_norm
                ) / math.sqrt(len(tapes_norm))
                bed_m *= 0.012 * 10 ** rng.uniform(-0.3, 0.3)
            mix = bed_m.copy()
            mode = (m0 + j) % 3
            if mode == 0:
                # W3 cadence: ~37 words/min
                secs = [0.4 + i * 58.3 / 36 + float(rng.uniform(-0.2, 0.2)) for i in range(37)]
            elif mode == 1:
                # W2 cadence: 4 bursts x 5 words
                secs = [15 * i + 1 + t for i in range(4) for t in np.cumsum([0, *rng.uniform(0.45, 1.05, 4)])]
            else:
                # Dense W1/mixed
                secs = [float(i * 3.2 + rng.uniform(0.2, 2.0)) for i in range(18)]
            for s_t in secs:
                st = int(s_t * 16000)
                if st < 0 or st + 16000 > minute_len:
                    continue
                x = tapered(read(next_no()))
                a, b = bounds(x)
                y, _, _, _ = component(x, bed_m[st : st + 16000], snr, float(10 ** rng.uniform(-0.3, 0.3)))
                mix[st : st + 16000] += y
            sc = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
            batch_min[j] = encode(mix, Counter(), "n", sc)

        # Slide BCWake dense per minute
        ring_offset = (RING_FRAMES - net.rf_frames) * 256
        seg_t = torch.as_tensor(batch_min[:, ring_offset:], device=device, dtype=torch.float32)
        with torch.inference_mode():
            mel = front(seg_t)
            h = net.encode(mel[:, None])
            ordered, _ = net.ticks_from_emb(h)
            zw = net.wake(ordered).squeeze(-1)  # (cur_m, T)
            zw_np = zw.cpu().numpy()
            m_l, e_l, a_l, z_l = [], [], [], []
            for j in range(cur_m):
                idxs = np.flatnonzero(zw_np[j] >= cand_cutoff)
                if len(idxs) == 0:
                    continue
                idx_t = torch.as_tensor(idxs, device=device, dtype=torch.long)
                emb4 = ordered[j, idx_t].view(len(idxs), net.n_taps, net.c_out)
                aux_j = net.head(emb4.mean(dim=-2))
                ends_m = (net.rf_frames - 1) + 8 * idxs
                mt = torch.stack([mel[j, e - mel_frames + 1 : e + 1, :] for e in ends_m], dim=0)
                m_l.append(mt.cpu().numpy())
                e_l.append(emb4.cpu().numpy())
                a_l.append(aux_j.cpu().numpy())
                z_l.append(zw_np[j, idxs])
            if z_l:
                z_cat = np.concatenate(z_l)
                push(
                    {"mel_tail": np.concatenate(m_l), "emb": np.concatenate(e_l), "aux": np.concatenate(a_l), "z_wake": z_cat},
                    np.full(len(z_cat), CLS_NEG, dtype=np.int64),
                    np.ones(len(z_cat), dtype=np.float32),
                )
                neg_collected += len(z_cat)
                counts["chatter_hard_neg"] += len(z_cat)

    data = {k: np.concatenate(v, axis=0) for k, v in feat_buf.items()}
    info = {
        "total_candidates": len(data["label"]),
        "class_counts": {str(c): int((data["label"] == c).sum()) for c in range(4)},
        "faint_count": int(data["is_faint"].sum()),
        "mining_counts": dict(counts),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    print("MINED VERIFIER DATA:", json.dumps(info, indent=2), flush=True)
    return data, info


def objective_verifier(logits4: torch.Tensor, y: torch.Tensor, w: torch.Tensor, lcfg: dict):
    cw = torch.as_tensor(lcfg.get("class_weights", [2.0, 2.0, 2.5, 1.5]), device=logits4.device, dtype=torch.float32)
    ce_per = F.cross_entropy(logits4, y, weight=cw, reduction="none")
    ce = (ce_per * w).sum() / w.sum().clamp_min(1e-6)

    eps = float(lcfg.get("label_smoothing", 0.01))
    s = accept_score(logits4)
    is_pos = y == CLS_FULL
    bce = torch.where(
        is_pos,
        (1.0 - eps) * F.softplus(-s) + eps * F.softplus(s),
        (1.0 - eps) * F.softplus(s) + eps * F.softplus(-s),
    )
    mw = torch.ones_like(w)
    mw = torch.where(y == CLS_NEG, mw * float(lcfg.get("margin_neg_weight", 1.5)), mw)
    mw = torch.where(y == CLS_CUT_AB, mw * float(lcfg.get("margin_ab_weight", 1.5)), mw)
    mw = torch.where(y == CLS_CUT_CO, mw * float(lcfg.get("margin_co_weight", 1.8)), mw)
    mw = torch.where(is_pos, mw * float(lcfg.get("margin_pos_weight", 1.5)), mw)
    margin = (bce * w * mw).sum() / (w * mw).sum().clamp_min(1e-6)

    total = float(lcfg.get("ce_weight", 1.0)) * ce + float(lcfg.get("margin_weight", 1.0)) * margin
    return total, {"loss": float(total.detach().item()), "ce": float(ce.detach().item()), "margin": float(margin.detach().item())}


def _build_clean_start_aligned_probes(dev_split):
    """Build 103x3 zero-confound start-aligned (full, cut) dev pairs (matches #47)."""
    rng = np.random.default_rng(7319)
    all_dev = [p for grp in dev_split.words for p in grp]
    yes = sorted(p for p in all_dev if p.startswith("marvin/"))
    no = sorted(p for p in all_dev if not p.startswith(("marvin/", "go/")))
    tape = next(iter(dev_split.noise.values()))
    out = []
    for path in yes:
        x = dev_split.read(path, 16000)
        a, b = bounds(x)
        cut_idx = max(0, b - int(rng.integers(1600, max(1600, min(4000, b - a - 320)) + 1)))
        stop = 16000 + int(rng.integers(-1024, 1024)) + b
        cut_pos = stop - b + cut_idx
        left = int(rng.integers(len(tape) - 48000))
        noise = tape[left : left + 48000].copy()
        noise *= 0.012 / max(1e-10, rms(noise))
        talk = dev_split.read(no[rng.integers(len(no))], 16000)
        talk = talk[bounds(talk)[0] :]
        if len(talk) >= 80:
            talk[:80] *= np.linspace(0, 1, 80)
        lvl = float(10 ** rng.uniform(-0.3, 0.3))
        for ctx in ("silence", "noise", "speech"):
            base_f = noise.copy() if ctx == "noise" else np.zeros(48000, "f")
            base_c = base_f.copy()
            if ctx == "speech":
                nc = min(len(talk), 48000 - cut_pos)
                base_c[cut_pos : cut_pos + nc] += talk[:nc] * 0.45
                nf = min(len(talk), 48000 - stop)
                base_f[stop : stop + nf] += talk[:nf] * 0.45
            seg_f = x[:b].copy()
            seg_c = x[:cut_idx].copy()
            base_f[stop - b : stop] += seg_f * lvl
            base_c[stop - b : cut_pos] += seg_c * lvl
            gain = min(1.0, 0.98 / max(1e-12, float(np.abs(base_f).max()), float(np.abs(base_c).max())))
            out.append((path, ctx, "cut", encode(base_c, Counter(), ctx, gain), {"remaining": max(0, cut_idx - a), "cut_samples": b - cut_idx, "removed_rms": float(rms(x[cut_idx:b])), "cut_pos": cut_pos}))
    return out


@torch.inference_mode()
def evaluate_verifier_dev(
    net: BCWake,
    front: FrontV2,
    ver: VerifV1,
    dev_split,
    cfg: dict,
    *,
    device: str = "cuda",
    precomputed: dict | None = None,
):
    """Evaluate frozen Stage-1 + VerifV1 on all 10 dev streams, frozen p14, UI-46, faint-8 & clean start-aligned."""
    if set(dev_split.noise) != {"running_tap"}:
        raise ValueError("development only")
    ver.eval()
    mel_frames = int(cfg["verifier"]["mel_frames"])
    cand_cutoff = float(cfg["cand_cutoff"])
    hw_cfg = cfg["hardware"]

    if precomputed is None:
        streams = {}
        for c in PRIMARY + NEG + ("0", "-5"):
            chunks, rows = [], []
            for x, _twin, r, ledger in scene(dev_split, "marvin", "dev", c, 60 if c in NEG else None):
                if ledger["mix_post_samples"]:
                    raise ValueError("clipping")
                chunks.append(x)
                rows.extend(r)
            ends = [r["end"] for r in rows if r["target"]]
            live = activity(chunks)[63::8]
            zw, sv = score_stream_with_verifier(net, front, ver, chunks, mel_frames=mel_frames, cand_cutoff=cand_cutoff, device=device)
            assert len(zw) == len(live)
            streams[c] = {"zw": zw, "sv": sv, "live": live, "ends": ends, "rows": rows}
        # Frozen p14 probes (721)
        p_meta, p_audio, p_live = [], [], []
        for p, c, u, x, g, info in cases(dev_split, "marvin"):
            enc = encode(x, Counter(), c, g)
            p_audio.append(enc)
            p_live.append(activity([enc])[63::8])
            p_meta.append({"path": p, "context": c, "kind": u, "meta": info})
        # Extract features & score verifier on probes
        p_zw, p_sv = [], []
        for i in range(0, len(p_audio), 32):
            arr = np.stack(p_audio[i : i + 32])
            raw = extract_tick_features_batch(net, front, arr, mel_frames=mel_frames, device=device)
            B, T = raw["z_wake"].shape
            sv_b = np.full((B, T), -np.inf, dtype=np.float32)
            zw_b = raw["z_wake"]
            need = zw_b >= cand_cutoff
            need[:, 1:] |= (zw_b[:, :-1] >= cand_cutoff)
            bs_i, ts_i = np.nonzero(need)
            if len(bs_i):
                mt = torch.as_tensor(raw["mel_tail"][bs_i, ts_i], device=device)
                em = torch.as_tensor(raw["emb"][bs_i, ts_i], device=device)
                ax = torch.as_tensor(raw["aux"][bs_i, ts_i], device=device)
                zz = torch.as_tensor(zw_b[bs_i, ts_i], device=device)
                sv_b[bs_i, ts_i] = accept_score(ver(mt, em, zz, ax)).cpu().numpy()
            p_zw.append(zw_b)
            p_sv.append(sv_b)
        p_zw = np.concatenate(p_zw, axis=0)
        p_sv = np.concatenate(p_sv, axis=0)
        p_live = np.stack(p_live)
        # Clean start-aligned 103x3 cut diagnostics
        c_items = _build_clean_start_aligned_probes(dev_split)
        c_audio = np.stack([it[3] for it in c_items])
        c_live = np.stack([activity([it[3]])[63::8] for it in c_items])
        c_zw, c_sv = [], []
        for i in range(0, len(c_audio), 32):
            raw = extract_tick_features_batch(net, front, c_audio[i : i + 32], mel_frames=mel_frames, device=device)
            B, T = raw["z_wake"].shape
            sv_b = np.full((B, T), -np.inf, dtype=np.float32)
            zw_b = raw["z_wake"]
            need = zw_b >= cand_cutoff
            need[:, 1:] |= (zw_b[:, :-1] >= cand_cutoff)
            bs_i, ts_i = np.nonzero(need)
            if len(bs_i):
                mt = torch.as_tensor(raw["mel_tail"][bs_i, ts_i], device=device)
                em = torch.as_tensor(raw["emb"][bs_i, ts_i], device=device)
                ax = torch.as_tensor(raw["aux"][bs_i, ts_i], device=device)
                zz = torch.as_tensor(zw_b[bs_i, ts_i], device=device)
                sv_b[bs_i, ts_i] = accept_score(ver(mt, em, zz, ax)).cpu().numpy()
            c_zw.append(zw_b)
            c_sv.append(sv_b)
        c_zw = np.concatenate(c_zw, axis=0)
        c_sv = np.concatenate(c_sv, axis=0)
        pre = {
            "streams": streams,
            "probes": (p_zw, p_sv, p_live, p_meta),
            "clean_cuts": (c_zw, c_sv, c_live, c_items),
        }
    else:
        pre = precomputed

    streams = pre["streams"]
    p_zw, p_sv, p_live, p_meta = pre["probes"]
    c_zw, c_sv, c_live, c_items = pre["clean_cuts"]

    # Stage-1 pre_supp oracle upper bound
    oracle = {}
    for c in PRIMARY:
        v = streams[c]
        times = FIRST + STEP * np.arange(len(v["zw"]))
        hit = 0
        for end in v["ends"]:
            m = (times >= end - STEP) & (times <= end + 4 * STEP)
            if (v["zw"][m] >= cand_cutoff).any():
                hit += 1
        oracle[c] = hit

    def eval_point(tau_acc, *, ext1=False, tau_lo=None, tau_hi=None, ext_combine="mean"):
        modes_out = []
        for g_idx, mode in enumerate(MODES):
            gated = (g_idx == 1)
            hits, fa, extra = [], [], 0
            for c in PRIMARY + NEG:
                v = streams[c]
                wakes, _st = decode_verifier_stream(
                    v["zw"], v["sv"], v["live"],
                    cand_cutoff=cand_cutoff, tau_acc=tau_acc, tau_lo=tau_lo, tau_hi=tau_hi,
                    ext1=ext1, ext_combine=ext_combine, gated=gated,
                )
                if c in PRIMARY:
                    wt = [FIRST + STEP * i for i in wakes]
                    m = matches(v["ends"], wt)
                    hits.append(m["hits"])
                    extra += len(m["extras"])
                else:
                    fa.append(len(wakes))
            # Frozen p14 cut counts (all-103, nonempty-102, UI-46, faint-8)
            by_src = {}
            for i, pm in enumerate(p_meta):
                if pm["kind"] != "cut" or pm["context"] == "legacy":
                    continue
                wk, _ = decode_verifier_stream(
                    p_zw[i], p_sv[i], p_live[i],
                    cand_cutoff=cand_cutoff, tau_acc=tau_acc, tau_lo=tau_lo, tau_hi=tau_hi,
                    ext1=ext1, ext_combine=ext_combine, gated=gated,
                )
                row = by_src.setdefault(pm["path"], {"meta": pm["meta"]})
                row[pm["context"]] = len(wk) > 0
            ab103 = sum(int(r["silence"] or r["noise"]) for r in by_src.values())
            co103 = sum(int(r["speech"]) for r in by_src.values())
            ab102 = sum(int(r["silence"] or r["noise"]) for r in by_src.values() if r["meta"]["remaining"] > 0)
            co102 = sum(int(r["speech"]) for r in by_src.values() if r["meta"]["remaining"] > 0)
            ui = [r for r in by_src.values() if r["meta"]["remaining"] > 0 and r["meta"]["cut_samples"] >= 2400 and r["meta"]["removed_rms"] >= 0.020 and (r["meta"]["remaining"] / max(1, r["meta"]["remaining"] + r["meta"]["cut_samples"])) < 0.75]
            ft = [r for r in by_src.values() if r["meta"]["removed_rms"] < 0.012]
            modes_out.append({
                "mode": mode,
                "hits": hits,
                "fa": fa,
                "extra": extra,
                "cuts": [ab103, co103, ab102, co102],
                "ui46": [len(ui), sum(int(r["silence"] or r["noise"]) for r in ui), sum(int(r["speech"]) for r in ui)],
                "faint8": [len(ft), sum(int(r["silence"] or r["noise"]) for r in ft), sum(int(r["speech"]) for r in ft)],
            })
        ok = (
            min(min(m["hits"]) for m in modes_out) >= 98
            and max(max(m["fa"]) for m in modes_out) <= 1
            and max(a - b for a, b in zip(modes_out[0]["hits"], modes_out[1]["hits"], strict=True)) <= 1
            and all(max(m["cuts"]) <= 1 for m in modes_out)
        )
        rank = [
            min(min(m["hits"]) for m in modes_out),
            sum(sum(m["hits"]) for m in modes_out),
            -sum(m["extra"] for m in modes_out),
            -max(max(m["fa"]) for m in modes_out),
        ]
        return {"tau": tau_acc, "ext1": ext1, "tau_lo": tau_lo, "tau_hi": tau_hi, "ext_combine": ext_combine, "pass": bool(ok), "rank": rank, "modes": modes_out}

    lo_t, hi_t, step_t = cfg["eval"]["tau_grid"]
    imm_curve = [eval_point(float(t), ext1=False) for t in np.arange(lo_t, hi_t + step_t * 0.5, step_t)]
    best_imm_fa1 = max((r for r in imm_curve if max(max(m["fa"]) for m in r["modes"]) <= 1), key=lambda r: r["rank"], default=None)
    best_imm_both = max((r for r in imm_curve if max(max(m["fa"]) for m in r["modes"]) <= 1 and all(max(m["cuts"]) <= 1 for m in r["modes"])), key=lambda r: r["rank"], default=None)
    best_imm_pass = max((r for r in imm_curve if r["pass"]), key=lambda r: r["rank"], default=None)

    # Compact ext1 sweep around best immediate FA<=1 tau
    ext_best_fa1 = ext_best_both = None
    if best_imm_fa1 is not None:
        base_t = best_imm_fa1["tau"]
        ext_rows = []
        for delta in cfg["eval"].get("ext_delta_grid", [0.5, 1.0, 1.5, 2.0]):
            for comb in cfg["eval"].get("ext_combine", ["mean", "latest"]):
                ext_rows.append(eval_point(base_t, ext1=True, tau_lo=base_t - float(delta), tau_hi=base_t + float(delta), ext_combine=comb))
        ext_best_fa1 = max((r for r in ext_rows if max(max(m["fa"]) for m in r["modes"]) <= 1), key=lambda r: r["rank"], default=None)
        ext_best_both = max((r for r in ext_rows if max(max(m["fa"]) for m in r["modes"]) <= 1 and all(max(m["cuts"]) <= 1 for m in r["modes"])), key=lambda r: r["rank"], default=None)

    # Detailed queue/latency/clean-cut stats at best_imm_fa1
    det = {}
    if best_imm_fa1 is not None:
        tau = best_imm_fa1["tau"]
        for c in PRIMARY + NEG + ("0", "-5"):
            v = streams[c]
            wk, st = decode_verifier_stream(v["zw"], v["sv"], v["live"], cand_cutoff=cand_cutoff, tau_acc=tau, ext1=False, gated=True)
            q_a = model_queue_service(v["live"], st["ver_calls_per_tick"], st["reserved_ticks"], hw_cfg, "opt2a")
            q_c = model_queue_service(v["live"], st["ver_calls_per_tick"], st["reserved_ticks"], hw_cfg, "opt2c")
            wt = [FIRST + STEP * i for i in wk]
            m = matches(v["ends"], wt) if v["ends"] else None
            det[c] = {
                "wakes": len(wk),
                "hits": m["hits"] if m else None,
                "strict_hits": m["strict_hits"] if m else None,
                "lat_p50_ms": float(np.median(m["delays"]) / 16.0) if (m and m["delays"]) else None,
                "lat_p90_ms": float(np.quantile(m["delays"], 0.9) / 16.0) if (m and m["delays"]) else None,
                "ver_calls": st["ver_calls"],
                "opt2a": q_a,
                "opt2c": q_c,
            }
        # Clean start-aligned 103 cuts at tau
        cs = {}
        for i, it in enumerate(c_items):
            wk, _ = decode_verifier_stream(c_zw[i], c_sv[i], c_live[i], cand_cutoff=cand_cutoff, tau_acc=tau, ext1=False, gated=False)
            row = cs.setdefault(it[0], {})
            row[it[1]] = len(wk) > 0
        det["clean_start_aligned_cuts103"] = {
            "aborted": sum(int(r["silence"] or r["noise"]) for r in cs.values()),
            "continued": sum(int(r["speech"]) for r in cs.values()),
        }

    return {
        "oracle_pre_supp": oracle,
        "best_imm_fa_le_1": best_imm_fa1,
        "best_imm_both_fa1_cuts1": best_imm_both,
        "best_imm_pass": best_imm_pass,
        "best_ext1_fa_le_1": ext_best_fa1,
        "best_ext1_both_fa1_cuts1": ext_best_both,
        "details_at_imm_fa1": det,
        "imm_curve": imm_curve,
    }


def train_verifier(
    mined: dict,
    net: BCWake,
    front: FrontV2,
    dev_split,
    cfg: dict,
    out_dir: Path,
    *,
    device: str = "cuda",
    deadline_monotonic: float | None = None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    ver = build_verifier(cfg).to(device)
    ema_ver = copy.deepcopy(ver).to(device)
    tcfg = cfg["train"]
    lcfg = cfg["loss"]
    epochs = int(tcfg["epochs"])
    bs = int(tcfg["batch_size"])
    peak_lr = float(tcfg["peak_lr"])
    floor_f = float(tcfg["floor_fraction"])
    warm = int(tcfg["warmup_epochs"])
    ema_d = float(tcfg.get("ema_decay", 0.985))
    review_eps = set(tcfg.get("review_epochs", [20, 40, 60, 80]))

    opt = torch.optim.AdamW(ver.parameters(), lr=peak_lr / max(1, warm), weight_decay=float(tcfg.get("weight_decay", 0.001)))

    # Keep mined tensors on CPU or GPU (~60 MB fits trivially on T4!)
    mel_t = torch.from_numpy(mined["mel_tail"]).to(device=device, dtype=torch.float32)
    emb_t = torch.from_numpy(mined["emb"]).to(device=device, dtype=torch.float32)
    aux_t = torch.from_numpy(mined["aux"]).to(device=device, dtype=torch.float32)
    zw_t = torch.from_numpy(mined["z_wake"]).to(device=device, dtype=torch.float32)
    y_t = torch.from_numpy(mined["label"]).to(device=device, dtype=torch.long)
    w_t = torch.from_numpy(mined["weight"]).to(device=device, dtype=torch.float32)

    # Balanced per-class index arrays for stable mini-batches
    cls_idx = [np.flatnonzero(mined["label"] == c) for c in range(4)]
    rng = np.random.default_rng(seed + 111)
    steps_per_ep = max(40, math.ceil(len(mined["label"]) / bs))
    n_per_cls = bs // 4
    history = []
    reviews = []

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"VERIFIER BUDGET STOP before epoch {ep}", flush=True)
            break
        if ep <= warm:
            lr = peak_lr * ep / max(1, warm)
        else:
            frac = (ep - warm) / max(1, epochs - warm)
            lr = peak_lr * (floor_f + (1.0 - floor_f) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr

        ver.train()
        t0 = time.monotonic()
        agg = defaultdict(list)
        for _ in range(steps_per_ep):
            picked = []
            for c in range(4):
                pool = cls_idx[c]
                if len(pool) > 0:
                    picked.append(pool[rng.integers(len(pool), size=n_per_cls)])
            idx = np.concatenate(picked)
            rng.shuffle(idx)
            it = torch.as_tensor(idx, device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            logits4 = ver(mel_t[it], emb_t[it], zw_t[it], aux_t[it])
            loss, st = objective_verifier(logits4, y_t[it], w_t[it], lcfg)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite verifier loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ver.parameters(), float(tcfg.get("clip", 2.0)), error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                for ep_, p_ in zip(ema_ver.parameters(), ver.parameters(), strict=True):
                    ep_.mul_(ema_d).add_(p_, alpha=1.0 - ema_d)
                for eb_, b_ in zip(ema_ver.buffers(), ver.buffers(), strict=True):
                    eb_.copy_(b_)
            for k, v in st.items():
                agg[k].append(v)

        rec = {"epoch": ep, "seconds": round(time.monotonic() - t0, 2), "lr": lr, "metrics": {k: float(np.mean(v)) for k, v in agg.items()}}
        history.append(rec)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if ep in (1, 10, 20, 40, 60, 80) or ep in review_eps:
            m = rec["metrics"]
            print(f"VER EP {ep:02d}/{epochs} ({rec['seconds']:.1f}s) lr={lr:.5f} loss={m['loss']:.3f} ce={m['ce']:.3f} mrg={m['margin']:.3f}", flush=True)

        if ep in review_eps or ep == epochs:
            ck = out_dir / f"ver_epoch_{ep:02d}.pt"
            torch.save({"ver": ver.state_dict(), "ema_ver": ema_ver.state_dict(), "epoch": ep, "config": cfg}, ck)
            ck.with_suffix(".sha256").write_text(digest(ck), encoding="utf-8")
            rep = evaluate_verifier_dev(net, front, copy.deepcopy(ema_ver).eval(), dev_split, cfg, device=device)
            (out_dir / f"dev_ver_{ep:02d}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            fa1 = rep["best_imm_fa_le_1"]
            both = rep["best_imm_both_fa1_cuts1"]
            ext1 = rep["best_ext1_fa_le_1"]
            print(
                f"VER REVIEW ep={ep} oracle={rep['oracle_pre_supp']} | "
                f"IMM FA<=1: {None if not fa1 else (fa1['tau'], fa1['modes'][0]['hits'], fa1['modes'][0]['cuts'], fa1['modes'][0]['ui46'])} | "
                f"IMM BOTH: {None if not both else (both['tau'], both['modes'][0]['hits'], both['modes'][0]['cuts'])} | "
                f"EXT1 FA<=1: {None if not ext1 else (ext1['tau_lo'], ext1['tau_hi'], ext1['modes'][0]['hits'], ext1['modes'][0]['cuts'])}",
                flush=True,
            )
            reviews.append({"epoch": ep, "best_imm_fa_le_1": fa1, "best_imm_both_fa1_cuts1": both, "best_ext1_fa_le_1": ext1})

    return reviews
