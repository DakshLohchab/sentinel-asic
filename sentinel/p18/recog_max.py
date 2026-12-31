"""Phase 1.8 Stage 1 v2 recognition-max implementation (fresh BCWake, zero cut loss).

Preserves BCWake C56_h24 (28,881 deployed params, RF=63 / 1,008 ms), frozen Stage 1
FrontV2 statistics, G4b_fixed gate, sparse cache, and frozen p14 dev evaluation.

Adds only train-side recognition improvements authorized in brief Section 3:
- Train-only confusable non-target mining with per-epoch repeat caps.
- Spike suppression strictly on confidently negative intervals (comp + full_neg),
  threshold=0.0, logging exact loss weight and gradient norm share.
- Target-RMS-relative competing speech overlap down to -6 dB SIR.
- Mild continuous DC / low-frequency drift (no silence edges).
- 0.9-1.1x speed perturbation with exact recomputed bounds and local SNR/SIR levels.
- Duration-balanced short (<350 ms) and long (>=650 ms) positives (no filtering).
"""

import copy
import functools
import json
import math
import operator
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from sentinel.data import BACKGROUND
from sentinel.download import digest
from sentinel.p11.bench import bounds, tapered
from sentinel.p13.data import component, encode, rms
from sentinel.p14.core import TARGET, WORDS
from sentinel.p17.decode import FIRST, STEP
from sentinel.p17.scenes import LAST_OTHER, N, check_snr
from sentinel.p17b.train import freq_mask, update_ema

from .budget import estimate_p18
from .evaluate import review_p18
from .front import FrontV2
from .scenes import KINDS, clear_window_p18
from .train import build_p18_net

TIMES = np.arange(FIRST, N + 1, STEP)
DEFAULT_CONFUSABLE = (
    "nine",
    "seven",
    "one",
    "learn",
    "down",
    "on",
    "follow",
    "forward",
    "happy",
    "five",
    "dog",
    "bird",
    "go",
    "house",
    "no",
    "right",
    "up",
    "off",
    "backward",
    "wow",
    "left",
)


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy())
    return sha256(arr.tobytes()).hexdigest()


def extract_frozen_front_payload(ckpt_path: Path, expected_ckpt_sha: str | None = None) -> dict:
    """Extract ONLY FrontV2 normalization buffers & metadata (never model weights)."""
    ckpt_path = Path(ckpt_path)
    actual_sha = digest(ckpt_path)
    if expected_ckpt_sha and actual_sha != expected_ckpt_sha:
        raise ValueError(f"Front source ckpt SHA-256 mismatch: {actual_sha} != {expected_ckpt_sha}")
    if ckpt_path.with_suffix(".sha256").is_file():
        side = ckpt_path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
        if actual_sha != side:
            raise ValueError(f"Front source ckpt sidecar mismatch: {actual_sha} != {side}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    front_sd = state["front"]
    mean_list = [float(x) for x in front_sd["mean"].cpu().tolist()]
    std_list = [float(x) for x in front_sd["std"].cpu().tolist()]
    floor_val = float(front_sd["floor_t"].item()) if "floor_t" in front_sd else 1e-6
    payload = {
        "source_ckpt_sha256": actual_sha,
        "power_floor": floor_val,
        "mean": mean_list,
        "std": std_list,
        "hann_sha256": _tensor_sha256(front_sd["hann"]),
        "bank_sha256": _tensor_sha256(front_sd["bank"]),
        "front_stats": state.get("front_stats", {}),
    }
    canonical = json.dumps(
        {"mean": mean_list, "std": std_list, "power_floor": floor_val},
        sort_keys=True,
    ).encode("utf-8")
    payload["stats_sha256"] = sha256(canonical).hexdigest()
    return payload


def load_frozen_front_v2(
    source_path: Path,
    cfg: dict,
    device: str,
    *,
    expected_ckpt_sha: str | None = None,
) -> tuple[FrontV2, dict]:
    """Load frozen Stage 1 FrontV2 stats from JSON payload or checkpoint (never refits)."""
    source_path = Path(source_path)
    exp_sha = expected_ckpt_sha or cfg.get("frozen_front_checkpoint_sha256")
    if source_path.suffix == ".json":
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if exp_sha and payload.get("source_ckpt_sha256") != exp_sha:
            raise ValueError(
                f"Frozen front JSON source SHA mismatch: {payload.get('source_ckpt_sha256')} != {exp_sha}"
            )
        canonical = json.dumps(
            {
                "mean": payload["mean"],
                "std": payload["std"],
                "power_floor": payload["power_floor"],
            },
            sort_keys=True,
        ).encode("utf-8")
        if sha256(canonical).hexdigest() != payload.get("stats_sha256"):
            raise ValueError("Frozen front JSON stats_sha256 mismatch")
    else:
        payload = extract_frozen_front_payload(source_path, expected_ckpt_sha=exp_sha)

    mean_t = torch.tensor(payload["mean"], dtype=torch.float32)
    std_t = torch.tensor(payload["std"], dtype=torch.float32)
    if mean_t.shape != (32,) or std_t.shape != (32,):
        raise ValueError(f"Expected 32-band FrontV2 stats, got {mean_t.shape}/{std_t.shape}")
    if not (torch.isfinite(mean_t).all() and torch.isfinite(std_t).all() and (std_t > 0).all()):
        raise ValueError("Invalid non-finite or non-positive FrontV2 stats")

    front = FrontV2(power_floor=float(payload["power_floor"])).to(device)
    if "hann_sha256" in payload and _tensor_sha256(front.hann) != payload["hann_sha256"]:
        raise ValueError("FrontV2 Hann window mismatch vs Stage 1")
    if "bank_sha256" in payload and _tensor_sha256(front.bank) != payload["bank_sha256"]:
        raise ValueError("FrontV2 Mel bank mismatch vs Stage 1")
    front.mean.copy_(mean_t.to(device))
    front.std.copy_(std_t.to(device))
    front.eval()
    for p in front.parameters():
        p.requires_grad_(False)
    return front, payload


def speed_perturb_waveform(x: np.ndarray, speed: float) -> tuple[np.ndarray, int, int]:
    """Resample 1D waveform by speed in [0.9, 1.1] and recompute exact [a, b] bounds."""
    if not (0.5 <= speed <= 2.0):
        raise ValueError(f"Unexpected speed factor: {speed}")
    if abs(speed - 1.0) < 1e-6:
        y = x.astype(np.float32, copy=True)
    else:
        n_in = len(x)
        n_out = max(160, round(n_in / speed))
        t_src = np.arange(n_out, dtype=np.float64) * float(speed)
        t_src = np.clip(t_src, 0.0, float(n_in - 1))
        y = np.interp(t_src, np.arange(n_in, dtype=np.float64), x.astype(np.float64)).astype(np.float32)
    a, b = bounds(y)
    return y, a, b


def apply_dc_drift(mix: np.ndarray, rng: np.random.Generator, scfg: dict) -> bool:
    """Add mild continuous DC offset + slow sinusoidal low-freq drift across full stream."""
    if rng.random() >= float(scfg.get("dc_drift_prob", 0.25)):
        return False
    dc_max = float(scfg.get("dc_offset_max", 0.008))
    amp_max = float(scfg.get("drift_amp_max", 0.012))
    f_lo, f_hi = scfg.get("drift_freq_range_hz", [0.15, 1.50])
    dc = float(rng.uniform(-dc_max, dc_max))
    amp = float(rng.uniform(0.0, amp_max))
    freq = float(rng.uniform(float(f_lo), float(f_hi)))
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    t = np.arange(len(mix), dtype=np.float64) / 16000.0
    mix += dc + amp * np.sin(2.0 * math.pi * freq * t + phase)
    return True


@dataclass
class StreamP18V2:
    pcm: np.ndarray
    scene: str
    snr: str
    group: str  # "pos", "comp", "amb"
    gain: float = 1.0
    targets: tuple = ()
    ends: tuple = ()
    competitors: tuple = ()
    auxiliary: tuple | None = None
    speed: float = 1.0
    sir_db: float | None = None
    dc_drift: bool = False
    target_bucket: str = ""


class DrawP18V2:
    """Train-only sampler with confusable mining, repeat caps, -6 dB SIR, speed & DC drift."""

    def __init__(self, train, cfg, seed=None, *, wav_cache=None):
        self.cfg = cfg
        self.scfg = cfg.get("scenes", {})
        self.groups = [defaultdict(list), defaultdict(list)]  # [non-target, marvin] by speaker
        self.confusable_by_spk = defaultdict(list)
        conf_words = set(self.scfg.get("confusable_words", DEFAULT_CONFUSABLE))
        all_paths = functools.reduce(operator.iadd, train.words, [])
        for p in all_paths:
            word, name = p.split("/")
            spk = name.split("_nohash_")[0]
            self.groups[int(word == "marvin")][spk].append(p)
            if word != "marvin" and word in conf_words:
                self.confusable_by_spk[spk].append(p)
        if not set(train.noise) <= set(BACKGROUND["train"]) or not all(self.groups):
            raise ValueError("training sources only")
        if train.root is not None:
            ref = json.loads(Path("results/phase1_3/partitions.json").read_text())["train"]
            if (
                sha256("\n".join(sorted(all_paths)).encode()).hexdigest() != ref["files_sha"]
                or set(train.noise) != set(ref["noise"])
            ):
                raise ValueError("unexpected training split")
        self.train = train
        self.wav_cache = wav_cache
        self.rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
        self.order = [[], []]
        self.conf_order = []
        self.count = Counter()
        self.epoch_uses = Counter()
        self.total_uses = Counter()
        self.index = 0
        self._pos_buckets = None  # lazily populated (train-only!)

    def begin_epoch(self):
        """Reset per-epoch source repeat counters (keeps RNG & speaker cycle continuous)."""
        self.epoch_uses.clear()

    def _read(self, path):
        if self.wav_cache is not None:
            x = self.wav_cache.get(path)
            if x is None:
                x = self.train.read(path, 16000)
                self.wav_cache[path] = x
            return x
        return self.train.read(path, 16000)

    def _ensure_pos_buckets(self):
        if self._pos_buckets is not None:
            return
        short_max = int(self.scfg.get("short_max_samples", 5600))
        long_min = int(self.scfg.get("long_min_samples", 10400))
        buckets = {"short": [], "mid": [], "long": []}
        for paths in self.groups[1].values():
            for p in paths:
                x = self._read(p)
                a, b = bounds(x)
                dur = b - a
                if dur < short_max:
                    buckets["short"].append(p)
                elif dur >= long_min:
                    buckets["long"].append(p)
                else:
                    buckets["mid"].append(p)
        self._pos_buckets = buckets

    def _draw_path_from_speakers(self, spk_map, order_list, max_repeats: int, tag: str):
        for _ in range(512):
            if not order_list:
                order_list.extend(self.rng.permutation(list(spk_map)).tolist())
            spk = order_list.pop()
            names = spk_map[spk]
            avail = [p for p in names if self.epoch_uses[p] < max_repeats]
            if not avail:
                continue
            return avail[int(self.rng.integers(len(avail)))]
        # Graceful cap fallback (never crash if small epoch/synthetic test hits cap)
        self.count[f"cap_fallback_{tag}"] += 1
        spk = list(spk_map)[int(self.rng.integers(len(spk_map)))]
        names = spk_map[spk]
        return names[int(self.rng.integers(len(names)))]

    def source(
        self,
        *,
        target: bool = False,
        max_duration: int = 16000,
        confusable: bool = False,
        bucket: str | None = None,
        allow_speed: bool = True,
    ):
        min_dur = int(self.scfg.get("min_source_samples", 640))
        max_rep = int(
            self.scfg.get("max_pos_repeats_per_epoch", 4)
            if target
            else self.scfg.get("max_neg_repeats_per_epoch", 2)
        )
        sp_prob = float(self.scfg.get("speed_perturb_prob", 0.40)) if allow_speed else 0.0
        sp_lo, sp_hi = self.scfg.get("speed_range", [0.90, 1.10])

        for _ in range(256):
            if target and bucket:
                self._ensure_pos_buckets()
                pool = self._pos_buckets.get(bucket) or []
                if pool:
                    avail = [p for p in pool if self.epoch_uses[p] < max_rep]
                    if avail:
                        path = avail[int(self.rng.integers(len(avail)))]
                    else:
                        self.count[f"cap_fallback_bucket_{bucket}"] += 1
                        path = pool[int(self.rng.integers(len(pool)))]
                else:
                    path = self._draw_path_from_speakers(self.groups[1], self.order[1], max_rep, "pos")
            elif target:
                path = self._draw_path_from_speakers(self.groups[1], self.order[1], max_rep, "pos")
            elif confusable and self.confusable_by_spk:
                path = self._draw_path_from_speakers(
                    self.confusable_by_spk, self.conf_order, max_rep, "conf"
                )
            else:
                path = self._draw_path_from_speakers(self.groups[0], self.order[0], max_rep, "neg")

            x_raw = self._read(path)
            speed = float(self.rng.uniform(float(sp_lo), float(sp_hi))) if self.rng.random() < sp_prob else 1.0
            x, a, b = speed_perturb_waveform(x_raw, speed)
            if b - a > max_duration or b - a < min_dur or rms(x[a:b]) < 1e-4:
                self.count["excluded_empty_or_too_long"] += 1
                continue
            self.epoch_uses[path] += 1
            self.total_uses[path] += 1
            return path, tapered(x), a, b, speed
        raise ValueError("insufficient training speech")

    def bed(self, snr: str):
        name, _, x = self.train.sample_noise(self.rng, N)
        self.count["bed_" + name] += 1
        if rms(x) < 1e-8:
            raise ValueError("silent bed")
        tape = x.astype(float) * (0.012 * 10 ** self.rng.uniform(-0.3, 0.3) / rms(x))
        return np.zeros(N, dtype=np.float64) if snr == "clean" else tape.copy(), tape

    def condition(self) -> str:
        return str(self.rng.choice(self.cfg["conditions"], p=self.cfg["probabilities"]))

    def _pick_bucket(self) -> str:
        u = self.rng.random()
        p_s = float(self.scfg.get("short_pos_prob", 0.28))
        p_l = float(self.scfg.get("long_pos_prob", 0.28))
        if u < p_s:
            return "short"
        if u < p_s + p_l:
            return "long"
        return "mid"

    def _add_competitor(
        self,
        mix,
        bed,
        snr,
        records,
        *,
        onset=None,
        end=None,
        fragment=False,
        target_rms=None,
        sir_db=None,
        confusable=None,
    ):
        limit = LAST_OTHER - onset if onset is not None else min(16000, end)
        if confusable is None:
            confusable = self.rng.random() < float(self.scfg.get("confusable_prob", 0.55))
        p, x, a, b, _spd = self.source(max_duration=limit, confusable=confusable)
        if fragment:
            b = a + max(400, (b - a) // 2)
        dur = b - a
        start = onset if onset is not None else end - dur
        stop = start + dur
        if not 0 <= start < stop <= LAST_OTHER:
            return None
        speech = tapered(x[a:b]) if dur >= 80 else x[a:b]
        sp_rms = max(1e-10, float(rms(speech)))
        bg = bed[start:stop]
        realized_sir = None
        if target_rms is not None and sir_db is not None:
            desired_comp_rms = float(target_rms) * (10.0 ** (-float(sir_db) / 20.0))
            factor = desired_comp_rms / sp_rms
            realized_sir = float(20.0 * np.log10(max(1e-10, target_rms) / max(1e-10, sp_rms * factor)))
        elif snr == "clean":
            factor = float(10 ** self.rng.uniform(-0.3, 0.3))
        else:
            factor = float(10 ** (float(snr) / 20) * rms(bg) / sp_rms)
        mix[start:stop] += factor * speech
        records.append((start, stop, p))
        return realized_sir

    def positive(self, kind: str) -> StreamP18V2:
        r = self.rng
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        bucket = self._pick_bucket()
        t1 = self.source(target=True, bucket=bucket)
        targets = [t1]
        gap = 0
        if kind == "pair":
            max_gap = 18560
            targets.append(self.source(target=True, max_duration=max_gap - 320, bucket=self._pick_bucket()))
            gap = max(
                int(r.integers(10400, min(14560, max_gap) + 1)),
                targets[1][3] - targets[1][2] + 320,
            )
        hi = 40960
        if kind == "pair":
            end = int(r.integers(FIRST, max(FIRST, hi - gap) + 1))
        elif kind == "late":
            end = int(r.integers(hi - 2047, hi + 1))
        else:
            end = int(r.integers(FIRST, hi + 1))
        ends = (end, end + gap) if kind == "pair" else (end,)
        onset = end - t1[3] + t1[2]

        # Render targets FIRST so competing speech SIR is measured against exact target RMS!
        regions = []
        primary_target_rms = None
        for idx_t, (t_end, (_path, x, a, b, _spd)) in enumerate(zip(ends, targets, strict=True)):
            offset = t_end - b
            src_start = max(0, -offset)
            dst_start = max(0, offset)
            # Handle speed-perturbed clips longer than 16,000 samples cleanly!
            clip_len = len(x)
            n_take = min(clip_len - src_start, N - dst_start)
            noise_win = np.pad(
                bed[dst_start : dst_start + min(clip_len, N - dst_start)],
                (src_start, max(0, clip_len - src_start - min(clip_len - src_start, N - dst_start))),
            )[:clip_len]
            gain_rnd = float(10 ** r.uniform(-0.3, 0.3))
            y, lo, hi_b, valid = component(x, noise_win, snr, gain_rnd)
            if (lo, hi_b) != (a, b):
                y = x.astype(float) * gain_rnd
                valid = False
            seg = y[src_start : src_start + n_take]
            mix[dst_start : dst_start + n_take] += seg
            if idx_t == 0:
                primary_target_rms = float(rms(y[a:b]))
            if valid and snr != "clean" and b <= src_start + n_take:
                regions.append((y[a:b], noise_win[a:b]))

        others = []
        realized_sir = None
        has_follower = r.random() < float(self.scfg.get("follower_prob", 0.30))
        if has_follower and ends[-1] <= LAST_OTHER - 4800:
            self._add_competitor(mix, bed, snr, others, onset=ends[-1])

        if kind in ("interrupt", "fragment"):
            s_lo, s_hi = self.scfg.get("interrupt_sir_range_db", [-3.0, 15.0])
            sir_req = float(r.uniform(float(s_lo), float(s_hi)))
            realized_sir = self._add_competitor(
                mix,
                bed,
                snr,
                others,
                end=max(6400, min(LAST_OTHER, end - 960, onset + 1280)),
                fragment=(kind == "fragment"),
                target_rms=primary_target_rms,
                sir_db=sir_req,
            )
        elif kind == "overlap":
            s_lo, s_hi = self.scfg.get("overlap_sir_range_db", [-6.0, 12.0])
            sir_req = float(r.uniform(float(s_lo), float(s_hi)))
            if r.random() < float(self.scfg.get("overlap_past_end_prob", 0.50)):
                past = int(r.integers(0, int(self.scfg.get("overlap_past_max", 4800)) + 1))
                ov_end = min(LAST_OTHER, max(6400, end + past))
            else:
                ov_end = min(max(6400, end - 320), LAST_OTHER)
            realized_sir = self._add_competitor(
                mix,
                bed,
                snr,
                others,
                end=ov_end,
                target_rms=primary_target_rms,
                sir_db=sir_req,
            )
        elif kind == "transient":
            t0 = max(0, onset - 3200)
            mix[t0 : t0 + 3200] += r.normal(0, 0.06, 3200) * np.hanning(3200)

        drifted = apply_dc_drift(mix, r, self.scfg)
        scale = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
        if snr != "clean" and regions:
            try:
                scale, _ = check_snr(regions, snr, scale)
            except ValueError:
                peak = max(float(np.abs(p).max()) for pair in regions for p in pair)
                if peak * scale > 1.0:
                    s2 = float(0.98 / peak)
                    try:
                        scale, _ = check_snr(regions, snr, s2)
                    except ValueError:
                        scale = min(scale, s2)

        aux = clear_window_p18(onset, end, TARGET) if kind in ("single", "late") and not others else None
        self.index += 1
        return StreamP18V2(
            pcm=encode(mix, self.count, "pos", scale),
            scene=kind,
            snr=snr,
            group="pos",
            gain=scale,
            targets=tuple(t[0] for t in targets),
            ends=ends,
            competitors=tuple(others),
            auxiliary=aux,
            speed=t1[4],
            sir_db=realized_sir,
            dc_drift=drifted,
            target_bucket=bucket,
        )

    def negative(self, idx: int, n_amb: int = 6) -> StreamP18V2:
        if idx < n_amb:
            is_sil = idx == 0
            bed, _ = self.bed("clean" if is_sil else "ambient")
            drifted = False if is_sil else apply_dc_drift(bed, self.rng, self.scfg)
            return StreamP18V2(
                pcm=encode(bed, self.count, "amb"),
                scene="silence" if is_sil else "ambient",
                snr="none",
                group="amb",
                dc_drift=drifted,
            )
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        others = []
        u = self.rng.random()
        aux = None
        if u < 0.28:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a, b, path = others[0]
                aux = clear_window_p18(a, b, WORDS.index(path.split("/")[0]))
        elif u < 0.56:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a = others[0][0]
                proposed = a + int(self.rng.integers(-2000, 1601))
                self._add_competitor(mix, bed, snr, others, end=min(LAST_OTHER, max(6400, proposed)))
        else:
            # Multi-word W2/W3 cadence bursts with confusable mining & repeat caps.
            n_words = int(self.rng.integers(3, 6))
            cursor = int(self.rng.integers(0, 4800))
            for _ in range(n_words):
                remain = LAST_OTHER - cursor
                if remain < 8000:
                    break
                conf = self.rng.random() < float(self.scfg.get("confusable_prob", 0.55))
                p, x, a, b, _spd = self.source(max_duration=min(16000, remain), confusable=conf)
                stop = cursor + (b - a)
                if stop > LAST_OTHER:
                    break
                speech = tapered(x[a:b]) if b - a >= 80 else x[a:b]
                bg = bed[cursor:stop]
                factor = (
                    float(10 ** self.rng.uniform(-0.3, 0.3))
                    if snr == "clean"
                    else float(10 ** (float(snr) / 20) * rms(bg) / max(1e-10, rms(speech)))
                )
                mix[cursor:stop] += factor * speech
                others.append((cursor, stop, p))
                cursor = stop + int(self.rng.integers(800, 8800))
            if not others:
                end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
                self._add_competitor(mix, bed, snr, others, end=end)
        drifted = apply_dc_drift(mix, self.rng, self.scfg)
        return StreamP18V2(
            pcm=encode(mix, self.count, "comp"),
            scene="other",
            snr=snr,
            group="comp",
            competitors=tuple(others),
            auxiliary=aux,
            dc_drift=drifted,
        )

    def batch(self):
        bs = int(self.cfg.get("batch", 64))
        n_pos = int(self.scfg.get("batch_pos", 24))
        n_amb = int(self.scfg.get("batch_amb", 6))
        n_neg = bs - n_pos
        pos_streams = [self.positive(KINDS[(self.index + k) % len(KINDS)]) for k in range(n_pos)]
        neg_streams = [self.negative(i, n_amb=n_amb) for i in range(n_neg)]
        batch = pos_streams + neg_streams
        for s in batch:
            self.count["scene_" + s.scene] += 1
            self.count["snr_" + s.snr] += 1
            self.count["group_" + s.group] += 1
            self.count["events"] += len(s.ends)
            if s.target_bucket:
                self.count["bucket_" + s.target_bucket] += 1
            if s.dc_drift:
                self.count["dc_drift_streams"] += 1
        return batch


@dataclass
class LabelsV2:
    events: np.ndarray        # (E, T) bool mask for [0, +256] ms positive peak pool
    rows: list
    negative: np.ndarray      # (B, T) bool mask for non-shoulder negative ticks
    group: np.ndarray         # (B,) int: 0=pos, 1=comp, 2=amb
    auxiliary: list           # (row, tick, class_id) in 0..34


def labels_recog_max(batch) -> LabelsV2:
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
        negative[i] = ~((delay >= -STEP) & (delay <= 4 * STEP)).any(0)
        eligible = (delay >= 0) & (delay <= 2 * STEP)
        owner = np.where(eligible, delay, np.inf).argmin(0)
        for j, valid in enumerate(eligible):
            pool = valid & (owner == j)
            if not pool.any():
                raise ValueError("empty positive pool")
            events.append(pool)
            rows.append(i)
    return LabelsV2(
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


def objective_recog_max(logits, aux, y: LabelsV2, loss_cfg: dict, *, return_spike_term: bool = False):
    """Recognition-max Stage 1 v2 objective (STRICTLY zero cut / zero pair-ranking loss)."""
    if float(loss_cfg.get("cut_weight", 0.0)) != 0.0 or float(loss_cfg.get("pair_rank_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v2 forbids cut and pair-ranking losses")

    def t(x):
        return torch.as_tensor(x, device=logits.device)

    eps = float(loss_cfg.get("label_smoothing", 0.005))
    spike_thr = float(loss_cfg.get("spike_threshold", 0.0))
    zero = logits.sum() * 0.0
    pos = comp = comp_hard = full_neg = amb = ce = spike = zero

    full_peaks = None
    if y.rows:
        full_peaks = logits[t(y.rows)].masked_fill(~t(y.events), -torch.inf).max(1).values
        pos = _bce_pos(full_peaks, eps).mean()

    comp_idx = np.flatnonzero(y.group == 1)
    spike_comp = zero
    if len(comp_idx):
        comp_z = logits[t(comp_idx)]
        c_costs = _bce_neg(comp_z, eps)
        w_frac = float(loss_cfg.get("comp_worst_frac", 0.70))
        comp = ((1.0 - w_frac) * c_costs.mean(1) + w_frac * c_costs.max(1).values).mean()
        k = min(int(loss_cfg.get("comp_hard_k", 16)), c_costs.numel())
        comp_hard = torch.topk(c_costs.reshape(-1), k).values.mean()
        sp_c = F.relu(comp_z - spike_thr).square()
        spike_comp = sp_c.max(1).values.mean() + sp_c.mean()

    pos_neg_mask = y.negative & (y.group[:, None] == 0)
    keep_fn = pos_neg_mask.any(1)
    spike_fn = zero
    if keep_fn.any():
        m = t(pos_neg_mask[keep_fn])
        fn_z = logits[t(np.flatnonzero(keep_fn))]
        fn_costs = _bce_neg(fn_z, eps)
        avg = (fn_costs * m).sum(1) / m.sum(1)
        worst = fn_costs.masked_fill(~m, -torch.inf).max(1).values
        full_neg = (0.5 * avg + 0.5 * worst).mean()
        sp_fn = F.relu(fn_z - spike_thr).square() * m
        spike_fn = sp_fn.max(1).values.mean() + sp_fn.sum() / m.sum()

    # Spike suppression applied STRICTLY on confidently negative intervals (comp + full_neg).
    spike = 0.75 * spike_comp + 0.25 * spike_fn

    amb_idx = np.flatnonzero(y.group == 2)
    if len(amb_idx):
        amb = _bce_neg(logits[t(amb_idx)], eps).mean()

    if y.auxiliary:
        a_rows, a_ticks, a_targets = t(y.auxiliary).T
        ce = F.cross_entropy(aux[a_rows, a_ticks], a_targets)

    pos_term = float(loss_cfg.get("pos_weight", 1.5)) * pos
    comp_term = float(loss_cfg.get("comp_weight", 1.1)) * comp
    comp_hard_term = float(loss_cfg.get("comp_hard_weight", 0.7)) * comp_hard
    full_neg_term = float(loss_cfg.get("full_neg_weight", 0.5)) * full_neg
    amb_term = float(loss_cfg.get("amb_weight", 0.25)) * amb
    aux_term = float(loss_cfg.get("aux_weight", 0.35)) * ce
    spike_w = float(loss_cfg.get("spike_weight", 0.20))
    spike_term = spike_w * spike

    total = pos_term + comp_term + comp_hard_term + full_neg_term + amb_term + aux_term + spike_term
    tot_val = float(total.detach().item())
    stats = {
        "loss": tot_val,
        "pos": float(pos.detach().item()),
        "comp": float(comp.detach().item()),
        "comp_hard": float(comp_hard.detach().item()),
        "full_neg": float(full_neg.detach().item()),
        "amb": float(amb.detach().item()),
        "aux_ce": float(ce.detach().item()),
        "spike": float(spike.detach().item()),
        "spike_weight": spike_w,
        "spike_term": float(spike_term.detach().item()),
        "spike_loss_share": float(spike_term.detach().item()) / max(1e-12, tot_val),
        "events": len(y.rows),
        "aux": len(y.auxiliary),
    }
    if full_peaks is not None:
        stats["peak_full_mean"] = float(full_peaks.detach().mean().item())
        stats["peak_full_min"] = float(full_peaks.detach().min().item())
    if len(comp_idx):
        mx = logits[t(comp_idx)].detach().max(1).values
        stats["max_comp_mean"] = float(mx.mean().item())
        stats["max_comp_global"] = float(mx.max().item())
    if return_spike_term:
        return total, stats, spike_term
    return total, stats


def measure_spike_grad_frac(net, total_loss, spike_term) -> float:
    """Measure ||grad(spike_term)|| / ||grad(total_loss)|| without mutating .grad."""
    params = [p for p in net.parameters() if p.requires_grad]
    g_tot = torch.autograd.grad(total_loss, params, retain_graph=True, allow_unused=True)
    g_spk = torch.autograd.grad(spike_term, params, retain_graph=True, allow_unused=True)
    tot_sq = sum(float(g.detach().pow(2).sum().item()) for g in g_tot if g is not None)
    spk_sq = sum(float(g.detach().pow(2).sum().item()) for g in g_spk if g is not None)
    return math.sqrt(spk_sq) / max(1e-12, math.sqrt(tot_sq))


def lr_at_v2(epoch: int, cfg: dict) -> float:
    warm = int(cfg["warmup"])
    if epoch <= warm:
        return float(cfg["peak_lr"]) * epoch / max(1, warm)
    frac = (epoch - warm) / max(1, int(cfg["epochs"]) - warm)
    floor = float(cfg["floor_fraction"])
    return float(cfg["peak_lr"]) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def signature_v2(cfg: dict, front_stats_sha: str) -> str:
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    h.update(front_stats_sha.encode("utf-8"))
    h.update(json.dumps(cfg, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


class TrainerP18V2:
    def __init__(self, train_split, cfg, front_source: Path, device: str, *, wav_cache=None):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
        if float(self.lcfg.get("cut_weight", 0.0)) != 0.0 or float(self.lcfg.get("pair_rank_weight", 0.0)) != 0.0:
            raise ValueError("Stage 1 v2 forbids cut and pair-ranking losses")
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
        # Load FROZEN FrontV2 statistics ONLY; BCWake is freshly initialized from seed!
        self.front, self.front_payload = load_frozen_front_v2(front_source, cfg, device)
        self.front_ref = {k: v.detach().cpu().clone() for k, v in self.front.state_dict().items()}
        self.net = build_p18_net(cfg).to(device)
        self.sig = signature_v2(cfg, self.front_payload["stats_sha256"])
        self.draw = DrawP18V2(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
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

    def step(self, *, update: bool = True, probe_spike_grad: bool = False):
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
        loss, stats, spike_term = objective_recog_max(z, aux, y, self.lcfg, return_spike_term=True)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        if probe_spike_grad:
            stats["spike_grad_frac"] = measure_spike_grad_frac(self.net, loss, spike_term)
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
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))


def fit_p18_v2(
    train_split,
    dev_split,
    cfg,
    front_source: Path,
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
        raise RuntimeError("Phase 1.8 Stage 1 v2 training must run on CUDA GPU only.")
    if float(cfg["loss"].get("cut_weight", 0.0)) != 0.0 or float(cfg["loss"].get("pair_rank_weight", 0.0)) != 0.0:
        raise ValueError("Stage 1 v2 forbids cut and pair-ranking losses")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18V2(train_split, cfg, front_source, device, wav_cache=wav_cache)
    cost = estimate_p18(trainer.net)
    if not cost["cold"]["fits_deadline"]:
        raise ValueError(f"Cold cycles {cost['cold']['cycles']} exceed deadline!")
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_payload, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [20, 40, 60]))
    ckpt_every = int(cfg.get("checkpoint_every", 10))
    stage1_target = int(cfg.get("stage1_milestone_target", 93))
    probe_grad = bool(cfg.get("train", {}).get("grad_probe_every_epoch", True))

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}: approaching 1 GPU hour cap.", flush=True)
            trainer.save(out / f"budget_stop_ep{ep - 1:02d}.pt")
            break
        trainer.draw.begin_epoch()
        t0 = time.monotonic()
        acc = defaultdict(list)
        for s_idx in range(steps):
            st = trainer.step(update=True, probe_spike_grad=(probe_grad and s_idx == 0))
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
            f"V2 EP {ep:03d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.5f} "
            f"loss={m['loss']:.3f} pos={m['pos']:.3f} comp={m['comp']:.3f} "
            f"spk={m['spike']:.3f}(sh={m['spike_loss_share']:.3f},g={m.get('spike_grad_frac', -1):.3f}) "
            f"aux={m['aux_ce']:.3f} | pkF={m.get('peak_full_mean', 0):.2f} "
            f"mxCmp={m.get('max_comp_global', 0):.2f} maxRep={max_neg_rep}",
            flush=True,
        )
        if ep % ckpt_every == 0 or ep in review_eps or ep == epochs:
            trainer.save(out / f"epoch_{ep:02d}.pt")
        if ep in review_eps:
            ev_net = copy.deepcopy(trainer.ema_net if trainer.ema_net is not None else trainer.net).eval()
            pick, rep = review_p18(ev_net, trainer.front, dev_split, out, ep, cost, stage1_target=stage1_target)
            trainer.reviews.append({
                "epoch": ep,
                "frozen_pass": pick["pass"],
                "stage1_v2_met": rep["stage1_milestone_met"],
                "best_fa_le_1": rep["best_fa_le_1"],
            })
    return trainer.reviews
