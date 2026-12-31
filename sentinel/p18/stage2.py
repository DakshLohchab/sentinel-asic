"""Phase 1.8 Stage 2a: recognition-preserving fine-tune from Stage 1 epoch_40.pt.

Design rules:
- Loads Stage 1 `ema_net` into both `net` and `ema_net`, and loads `front` FROZEN.
- Uses continuous noise beds (no digital-zero cliff at t = end) and retains ALL
  MARVIN duration ranges (<350 ms, >=800 ms, censored) for positive supervision.
- Applies a gentle acoustic cut + pair-ranking penalty ONLY on training cut twins
  passing (remaining >= 640, removed_rms >= 0.015), leaving frozen p14 dev eval
  and denominators untouched.
- Damps high-SNR 20 dB competitor outlier spikes and logs `cut_share_frac` every epoch.
"""

import copy
import functools
import json
import math
import operator
import random
import time
from collections import Counter, defaultdict
from copy import deepcopy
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


@dataclass
class StreamP18S2:
    pcm: np.ndarray
    scene: str
    snr: str
    group: str  # "pos", "cut", "comp", "amb"
    context: str = "noise"
    pair_id: int | None = None
    cut_valid: bool = False
    removed_rms: float = 0.0
    remaining: int = 0
    cut_samples: int = 0
    gain: float = 1.0
    targets: tuple = ()
    ends: tuple = ()
    competitors: tuple = ()
    auxiliary: tuple | None = None  # (tick, class_id) in 0..34


class DrawP18S2:
    """Train-only continuous-bed sampler with paired acoustic (full, cut) probes."""

    def __init__(self, train, cfg, seed=None, *, wav_cache=None):
        self.cfg = cfg
        self.scfg = cfg.get("scenes", {})
        self.groups = [defaultdict(list), defaultdict(list)]
        all_paths = functools.reduce(operator.iadd, train.words, [])
        for p in all_paths:
            word, name = p.split("/")
            self.groups[int(word == "marvin")][name.split("_nohash_")[0]].append(p)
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
        self.count = Counter()
        self.index = 0

    def _read(self, path):
        if self.wav_cache is not None:
            x = self.wav_cache.get(path)
            if x is None:
                x = self.train.read(path, 16000)
                self.wav_cache[path] = x
            return x
        return self.train.read(path, 16000)

    def state(self):
        return deepcopy(
            {
                "rng": self.rng.bit_generator.state,
                "order": self.order,
                "count": dict(self.count),
                "index": self.index,
            }
        )

    def restore(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.order = deepcopy(state["order"])
        self.count = Counter(state["count"])
        self.index = state["index"]

    def source(self, target=False, max_duration=16000):
        """Draw training speech without dropping censored, short, long, or weak clips."""
        g = int(target)
        min_dur = int(self.scfg.get("min_source_samples", 640))
        for _ in range(256):
            if not self.order[g]:
                self.order[g] = self.rng.permutation(list(self.groups[g])).tolist()
            names = self.groups[g][self.order[g].pop()]
            path = names[self.rng.integers(len(names))]
            x = self._read(path)
            a, b = bounds(x)
            if b - a > max_duration or b - a < min_dur or rms(x[a:b]) < 1e-4:
                self.count["excluded_empty_or_too_long"] += 1
                continue
            return path, x, tapered(x), a, b
        raise ValueError("insufficient training speech")

    def bed(self, snr):
        name, _, x = self.train.sample_noise(self.rng, N)
        self.count["bed_" + name] += 1
        if rms(x) < 1e-8:
            raise ValueError("silent bed")
        tape = x.astype(float) * (0.012 * 10 ** self.rng.uniform(-0.3, 0.3) / rms(x))
        return np.zeros(N, dtype=np.float64) if snr == "clean" else tape.copy(), tape

    def condition(self):
        return str(self.rng.choice(self.cfg["conditions"], p=self.cfg["probabilities"]))

    def _add_competitor(self, mix, bed, snr, records, *, onset=None, end=None, fragment=False, gain_scale=None):
        limit = LAST_OTHER - onset if onset is not None else min(16000, end)
        p, _raw, x, a, b = self.source(max_duration=limit)
        if fragment:
            b = a + max(400, (b - a) // 2)
        start = onset if onset is not None else end - (b - a)
        stop = start + b - a
        if not 0 <= start < stop <= LAST_OTHER:
            return
        speech = tapered(x[a:b]) if b - a >= 80 else x[a:b]
        bg = bed[start:stop]
        if gain_scale is not None:
            factor = float(gain_scale)
        elif snr == "clean":
            factor = float(10 ** self.rng.uniform(-0.3, 0.3))
        else:
            factor = float(10 ** (float(snr) / 20) * rms(bg) / max(1e-10, rms(speech)))
        mix[start:stop] += factor * speech
        records.append((start, stop, p))

    def _safe_scale_snr(self, regions, snr, scale):
        if snr == "clean" or not regions:
            return scale
        try:
            scale, _ = check_snr(regions, snr, scale)
            return scale
        except ValueError:
            peak = max(float(np.abs(p).max()) for pair in regions for p in pair)
            if peak * scale > 1.0:
                s2 = float(0.98 / peak)
                try:
                    s2, _ = check_snr(regions, snr, s2)
                    return s2
                except ValueError:
                    return min(scale, s2)
            return scale

    def _place_target_segment(self, mix, bed, snr, x, a, b, t_end, width, *, fade_end=False, gain_rnd=1.0):
        """Render x[:width] aligned so sample index width lands at t_end."""
        offset = t_end - b
        src_start = max(0, -offset)
        dst_start = max(0, offset)
        noise = np.pad(
            bed[dst_start : dst_start + 16000],
            (src_start, max(0, 16000 - src_start - min(16000 - src_start, N - dst_start))),
        )[:16000]
        y, lo, hi_b, valid = component(x, noise, snr, gain_rnd)
        if (lo, hi_b) != (a, b):
            y = x.astype(float) * gain_rnd
            valid = False
        if valid and fade_end and width == b and b - a >= 80:
            active = y[a:b].copy()
            active[-80:] *= np.linspace(1.0, 0.0, 80)
            y *= rms(y[a:b]) / max(1e-10, rms(active))
        if fade_end:
            seg = y[:width].copy()
            if len(seg) > 0:
                f = min(80, len(seg))
                seg[-f:] *= np.linspace(1.0, 0.0, f)
            start = t_end - width
            if start < 0:
                seg = seg[-start:]
                start = 0
            stop = min(N, start + len(seg))
            mix[start:stop] += seg[: stop - start]
        else:
            seg_len = min(len(y), N - dst_start)
            seg = y[src_start : src_start + seg_len]
            stop = min(N, dst_start + len(seg))
            mix[dst_start:stop] += seg[: stop - dst_start]
        return (y[a:b], noise[a:b]) if valid and snr != "clean" and b <= len(y) and dst_start + (b - src_start) <= N else None

    def positive(self, kind: str):
        r = self.rng
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        t1 = self.source(target=True)
        targets = [t1]
        gap = 0
        if kind == "pair":
            max_gap = 18560
            targets.append(self.source(target=True, max_duration=max_gap - 320))
            gap = max(
                int(r.integers(10400, min(14560, max_gap) + 1)),
                targets[1][4] - targets[1][3] + 320,
            )
        hi = 40960
        if kind == "pair":
            end = int(r.integers(FIRST, max(FIRST, hi - gap) + 1))
        elif kind == "late":
            end = int(r.integers(hi - 2047, hi + 1))
        else:
            end = int(r.integers(FIRST, hi + 1))
        ends = (end, end + gap) if kind == "pair" else (end,)
        onset = end - t1[4] + t1[3]

        others = []
        has_follower = r.random() < float(self.scfg.get("follower_prob", 0.35))
        if has_follower and ends[-1] <= LAST_OTHER - 4800:
            self._add_competitor(mix, bed, snr, others, onset=ends[-1])

        if kind in ("interrupt", "fragment"):
            self._add_competitor(
                mix, bed, snr, others,
                end=max(6400, min(LAST_OTHER, end - 960, onset + 1280)),
                fragment=(kind == "fragment"),
            )
        elif kind == "overlap":
            if r.random() < float(self.scfg.get("overlap_past_end_prob", 0.50)):
                past = int(r.integers(0, int(self.scfg.get("overlap_past_max", 4800)) + 1))
                ov_end = min(LAST_OTHER, max(6400, end + past))
            else:
                ov_end = min(max(6400, end - 320), LAST_OTHER)
            self._add_competitor(mix, bed, snr, others, end=ov_end)
        elif kind == "transient":
            t0 = max(0, onset - 3200)
            mix[t0 : t0 + 3200] += r.normal(0, 0.06, 3200) * np.hanning(3200)

        regions = []
        for t_end, (_path, _raw, x, a, b) in zip(ends, targets, strict=True):
            gain_rnd = float(10 ** r.uniform(-0.3, 0.3))
            reg = self._place_target_segment(mix, bed, snr, x, a, b, t_end, len(x), fade_end=False, gain_rnd=gain_rnd)
            if reg is not None:
                regions.append(reg)

        scale = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
        scale = self._safe_scale_snr(regions, snr, scale)
        aux = clear_window_p18(onset, end, TARGET) if kind in ("single", "late") and not others else None
        ctx = "speech" if has_follower else ("clean" if snr == "clean" else "noise")
        pair_id = self.index
        self.index += 1
        return StreamP18S2(
            pcm=encode(mix, self.count, "pos", scale),
            scene=kind,
            snr=snr,
            group="pos",
            context=ctx,
            pair_id=pair_id,
            gain=scale,
            targets=tuple(t[0] for t in targets),
            ends=ends,
            competitors=tuple(others),
            auxiliary=aux,
        )

    def paired_full_cut(self):
        """Render matched (full, cut) pair on a continuous noise bed or speech follower.

        NEVER introduces a digital-zero cliff after t = end. Keeps ALL full durations
        for positive supervision; marks cut_valid=False when remaining < cut_min_remaining
        or raw removed_rms < cut_min_removed_rms so only genuine acoustic cuts enter
        the training cut/pair losses.
        """
        r = self.rng
        snr = self.condition()
        bed, _ = self.bed(snr)
        base = bed.copy()
        path, raw_x, x, a, b = self.source(target=True)
        cut_lo = int(self.scfg.get("cut_min_samples", 1600))
        cut_hi = int(self.scfg.get("cut_max_samples", 4000))
        min_rem = int(self.scfg.get("cut_min_remaining", 640))
        min_rrms = float(self.scfg.get("cut_min_removed_rms", 0.015))
        speech_p = float(self.scfg.get("cut_speech_follower_prob", 0.45))
        splice_full_p = float(self.scfg.get("cut_splice_full_prob", 0.50))

        # Keep continuous bed across the whole stream; optionally add speech follower at end.
        has_follower = r.random() < speech_p
        hi = min(29696, LAST_OTHER - 4800) if has_follower else 40960
        end = int(r.integers(FIRST, max(FIRST, hi) + 1))
        onset = end - b + a

        others = []
        if has_follower and end <= LAST_OTHER - 4800:
            loud_all = bool(self.scfg.get("cut_speech_follower_loud_all_snr", False))
            lo_g, hi_g = self.scfg.get("cut_speech_follower_gain_range", [0.35, 0.75])
            use_loud = (snr == "clean") or (loud_all and snr in ("20", "10"))
            gain_ov = float(r.uniform(float(lo_g), float(hi_g))) if use_loud else None
            self._add_competitor(base, bed, snr, others, onset=end, gain_scale=gain_ov)

        removed = int(r.integers(cut_lo, cut_hi + 1))
        cut_idx = max(0, b - removed)
        actual_removed = b - cut_idx
        remaining = max(0, cut_idx - a)
        # Measure raw removed RMS on original clip (exact same convention as p14/fragments.py).
        removed_rms = float(rms(raw_x[cut_idx:b])) if cut_idx < b else 0.0
        cut_valid = (
            actual_removed >= cut_lo
            and remaining >= min_rem
            and removed_rms >= min_rrms
        )
        if not cut_valid:
            self.count["cut_skipped_weak_or_short"] += 1
        else:
            self.count["cut_valid_pairs"] += 1

        full = base.copy()
        cut = base.copy()
        gain_rnd = float(10 ** r.uniform(-0.3, 0.3))
        # Compute shared target component once so full & cut have identical voice, gain, and phase.
        offset = end - b
        src_start = max(0, -offset)
        dst_start = max(0, offset)
        noise = np.pad(
            bed[dst_start : dst_start + 16000],
            (src_start, max(0, 16000 - src_start - min(16000 - src_start, N - dst_start))),
        )[:16000]
        y, lo, hi_b, valid = component(x, noise, snr, gain_rnd)
        if (lo, hi_b) != (a, b):
            y = x.astype(float) * gain_rnd
            valid = False
        splice_full = r.random() < splice_full_p
        if valid and splice_full and b - a >= 80:
            active = y[a:b].copy()
            active[-80:] *= np.linspace(1.0, 0.0, 80)
            y *= rms(y[a:b]) / max(1e-10, rms(active))

        # Full twin: either natural tail or 80-sample fade at b (prevents 5 ms fade shortcut).
        if splice_full:
            seg_f = y[:b].copy()
            if len(seg_f) > 0:
                f = min(80, len(seg_f))
                seg_f[-f:] *= np.linspace(1.0, 0.0, f)
            sf = end - b
        else:
            seg_f = y[src_start : src_start + min(len(y) - src_start, N - dst_start)]
            sf = dst_start
        if sf < 0:
            seg_f = seg_f[-sf:]
            sf = 0
        ef = min(N, sf + len(seg_f))
        full[sf:ef] += seg_f[: ef - sf]

        # Cut twin: align cut boundary to exact same sample offset `end`, fade 80 samples.
        width_c = max(0, b - actual_removed)
        if width_c > 0:
            seg_c = y[:width_c].copy()
            f = min(80, len(seg_c))
            seg_c[-f:] *= np.linspace(1.0, 0.0, f)
            sc = end - width_c
            if sc < 0:
                seg_c = seg_c[-sc:]
                sc = 0
            ec = min(N, sc + len(seg_c))
            cut[sc:ec] += seg_c[: ec - sc]

        regions = [(y[a:b], noise[a:b])] if valid and snr != "clean" and b <= len(y) else []
        scale = min(1.0, 0.98 / max(1e-12, float(np.abs(full).max()), float(np.abs(cut).max()), float(np.abs(base).max())))
        scale = self._safe_scale_snr(regions, snr, scale)
        aux = clear_window_p18(onset, end, TARGET) if not others else None
        ctx = "speech" if has_follower else ("clean" if snr == "clean" else "noise")
        pair_id = self.index
        self.index += 1
        full_stream = StreamP18S2(
            pcm=encode(full, self.count, "pos", scale),
            scene="paired_full",
            snr=snr,
            group="pos",
            context=ctx,
            pair_id=pair_id,
            cut_valid=cut_valid,
            removed_rms=removed_rms,
            remaining=remaining,
            cut_samples=actual_removed,
            gain=scale,
            targets=(path,),
            ends=(end,),
            competitors=tuple(others),
            auxiliary=aux,
        )
        cut_stream = StreamP18S2(
            pcm=encode(cut, self.count, "cut", scale),
            scene="paired_cut",
            snr=snr,
            group="cut",
            context=ctx,
            pair_id=pair_id,
            cut_valid=cut_valid,
            removed_rms=removed_rms,
            remaining=remaining,
            cut_samples=actual_removed,
            gain=scale,
            targets=(path,),
            ends=(end,),  # reference endpoint for window alignment ONLY (never a positive label!)
            competitors=tuple(others),
        )
        return full_stream, cut_stream

    def negative(self, idx: int, n_amb: int = 6):
        if idx < n_amb:
            is_sil = idx == 0
            bed, _ = self.bed("clean" if is_sil else "ambient")
            return StreamP18S2(
                pcm=encode(bed, self.count, "amb"),
                scene="silence" if is_sil else "ambient",
                snr="none",
                group="amb",
                context="silence" if is_sil else "noise",
            )
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        others = []
        u = self.rng.random()
        p_single = float(self.scfg.get("comp_single_prob", 0.25))
        p_pair = float(self.scfg.get("comp_pair_prob", 0.25))
        aux = None
        if u < p_single:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a, b, path = others[0]
                aux = clear_window_p18(a, b, WORDS.index(path.split("/")[0]))
        elif u < p_single + p_pair:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a = others[0][0]
                proposed = a + int(self.rng.integers(-2000, 1601))
                self._add_competitor(mix, bed, snr, others, end=min(LAST_OTHER, max(6400, proposed)))
        else:
            # Extra W2/W3 multi-word bursts (3-5 sequential words).
            n_words = int(self.rng.integers(3, 6))
            cursor = int(self.rng.integers(0, 4800))
            for _ in range(n_words):
                remain = LAST_OTHER - cursor
                if remain < 8000:
                    break
                p, _raw, x, a, b = self.source(max_duration=min(16000, remain))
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
        return StreamP18S2(
            pcm=encode(mix, self.count, "comp"),
            scene="other",
            snr=snr,
            group="comp",
            context="clean" if snr == "clean" else "noise",
            competitors=tuple(others),
            auxiliary=aux,
        )

    def batch(self):
        bs = int(self.cfg.get("batch", 64))
        n_pos = int(self.scfg.get("batch_pos", 20))
        n_pairs = int(self.scfg.get("batch_pairs", 12))
        n_amb = int(self.scfg.get("batch_amb", 6))
        if n_pairs > n_pos:
            raise ValueError("batch_pairs cannot exceed batch_pos")
        n_unpaired = n_pos - n_pairs
        n_neg = bs - n_pos - n_pairs
        if n_neg < n_amb:
            raise ValueError("batch too small for comp + amb")

        pos_streams = [
            self.positive(KINDS[(self.index + k) % len(KINDS)])
            for k in range(n_unpaired)
        ]
        cut_streams = []
        for _ in range(n_pairs):
            fs, cs = self.paired_full_cut()
            pos_streams.append(fs)
            cut_streams.append(cs)
        neg_streams = [self.negative(i, n_amb=n_amb) for i in range(n_neg)]
        batch = pos_streams + cut_streams + neg_streams
        for s in batch:
            self.count["scene_" + s.scene] += 1
            self.count["snr_" + s.snr] += 1
            self.count["group_" + s.group] += 1
            if s.group == "pos":
                self.count["events"] += len(s.ends)
        return batch


@dataclass
class LabelsP18S2:
    events: np.ndarray          # (E, T) bool mask for [0, +256] ms positive peak pool
    rows: list                  # len E: stream index of each full event
    event_is_short: np.ndarray  # (E,) bool: complete target duration < 350 ms (5600 samples)
    pair_event_idx: list        # len P: indices into rows/events for valid paired full events
    pair_cut_rows: list         # len P: matched valid cut stream index
    pair_cut_windows: np.ndarray  # (P, T) bool mask around cut endpoint [e-128, e+512] ms
    cut_valid_rows: list        # stream indices of valid cut streams (remaining>=640, rrms>=0.015)
    cut_is_speech: np.ndarray   # (C,) bool: valid cut stream has speech follower (continued)
    full_neg: np.ndarray        # (B, T) bool mask for pos non-shoulder ticks
    group: np.ndarray           # (B,) int: 0=pos, 1=cut, 2=comp, 3=amb
    auxiliary: list             # (row, tick, class_id) in 0..34


def labels_stage2(batch):
    T = len(TIMES)
    rows, events, event_is_short, aux = [], [], [], []
    pair_event_idx, pair_cut_rows, pair_cut_windows = [], [], []
    full_neg = np.zeros((len(batch), T), bool)
    group = np.zeros(len(batch), np.int64)
    cut_by_pair = {}
    cut_valid_rows, cut_is_speech = [], []

    for i, s in enumerate(batch):
        if s.group == "pos":
            group[i] = 0
        elif s.group == "cut":
            group[i] = 1
            if s.cut_valid:
                cut_valid_rows.append(i)
                cut_is_speech.append(s.context == "speech")
                if s.pair_id is not None:
                    cut_by_pair[s.pair_id] = i
        elif s.group == "comp":
            group[i] = 2
        else:
            group[i] = 3

    for i, s in enumerate(batch):
        if s.auxiliary is not None:
            tick, cls_id = s.auxiliary
            if 0 <= tick < T and 0 <= cls_id < 35:
                aux.append((i, tick, cls_id))
        if group[i] != 0 or not s.ends:
            continue
        delay = TIMES[None, :] - np.asarray(sorted(s.ends))[:, None]
        shoulder = (delay >= -STEP) & (delay <= 4 * STEP)
        full_neg[i] = ~shoulder.any(0)
        eligible = (delay >= 0) & (delay <= 2 * STEP)
        owner = np.where(eligible, delay, np.inf).argmin(0)
        c_idx = cut_by_pair.get(s.pair_id) if s.pair_id is not None else None
        # For paired_full, recover original complete duration = remaining + cut_samples.
        dur = (s.remaining + s.cut_samples) if s.scene == "paired_full" else 0
        is_short = bool(0 < dur < 5600)
        for j, valid in enumerate(eligible):
            pool = valid & (owner == j)
            if not pool.any():
                raise ValueError("empty positive pool")
            ev_i = len(rows)
            events.append(pool)
            rows.append(i)
            event_is_short.append(is_short)
            if c_idx is not None:
                pair_event_idx.append(ev_i)
                pair_cut_rows.append(c_idx)
                pair_cut_windows.append(shoulder[j])

    return LabelsP18S2(
        events=np.array(events, bool).reshape(-1, T),
        rows=rows,
        event_is_short=np.array(event_is_short, bool),
        pair_event_idx=pair_event_idx,
        pair_cut_rows=pair_cut_rows,
        pair_cut_windows=np.array(pair_cut_windows, bool).reshape(-1, T),
        cut_valid_rows=cut_valid_rows,
        cut_is_speech=np.array(cut_is_speech, bool),
        full_neg=full_neg,
        group=group,
        auxiliary=aux,
    )


def _bce_pos(z, eps):
    return (1.0 - eps) * F.softplus(-z) + eps * F.softplus(z)


def _bce_neg(z, eps):
    return (1.0 - eps) * F.softplus(z) + eps * F.softplus(-z)


def objective_stage2(logits, aux, y: LabelsP18S2, loss_cfg: dict):
    """Recognition-preserving Stage 2 objective with gentle cut & outlier spike damping."""
    def t(x):
        return torch.as_tensor(x, device=logits.device)

    eps = float(loss_cfg.get("label_smoothing", 0.005))
    zero = logits.sum() * 0.0
    pos = comp = comp_hard = full_neg = amb = ce = cut_loss = pair_rank = spike = zero

    full_peaks = None
    if y.rows:
        full_peaks = logits[t(y.rows)].masked_fill(~t(y.events), -torch.inf).max(1).values
        p_vec = _bce_pos(full_peaks, eps)
        short_w = float(loss_cfg.get("short_pos_boost", 1.0))
        if short_w != 1.0 and y.event_is_short.any():
            pw = torch.where(t(y.event_is_short), logits.new_tensor(short_w), logits.new_tensor(1.0))
            pos = (p_vec * pw).sum() / pw.sum()
        else:
            pos = p_vec.mean()

    comp_idx = np.flatnonzero(y.group == 2)
    if len(comp_idx):
        comp_z = logits[t(comp_idx)]
        c_costs = _bce_neg(comp_z, eps)
        w_frac = float(loss_cfg.get("comp_worst_frac", 0.70))
        comp = ((1.0 - w_frac) * c_costs.mean(1) + w_frac * c_costs.max(1).values).mean()
        k = min(int(loss_cfg.get("comp_hard_k", 16)), c_costs.numel())
        comp_hard = torch.topk(c_costs.reshape(-1), k).values.mean()
        thr = float(loss_cfg.get("spike_threshold", 1.0))
        sp = F.relu(comp_z - thr).square()
        spike = sp.max(1).values.mean() + sp.mean()

    keep_fn = y.full_neg.any(1)
    if keep_fn.any():
        m = t(y.full_neg[keep_fn])
        fn_costs = _bce_neg(logits[t(np.flatnonzero(keep_fn))], eps)
        avg = (fn_costs * m).sum(1) / m.sum(1)
        worst = fn_costs.masked_fill(~m, -torch.inf).max(1).values
        full_neg = (0.5 * avg + 0.5 * worst).mean()

    amb_idx = np.flatnonzero(y.group == 3)
    if len(amb_idx):
        amb = _bce_neg(logits[t(amb_idx)], eps).mean()

    if y.auxiliary:
        a_rows, a_ticks, a_targets = t(y.auxiliary).T
        ce = F.cross_entropy(aux[a_rows, a_ticks], a_targets)

    # Gentle cut penalty on acoustically valid training cut twins ONLY.
    cut_peaks = None
    if y.cut_valid_rows:
        cut_z = logits[t(y.cut_valid_rows)]
        cut_peaks = cut_z.max(1).values
        cut_costs = _bce_neg(cut_z, eps)
        cw_frac = float(loss_cfg.get("cut_worst_frac", 0.80))
        cut_vec = (1.0 - cw_frac) * cut_costs.mean(1) + cw_frac * cut_costs.max(1).values
        sp_w = float(loss_cfg.get("cut_speech_extra_weight", 1.0))
        if sp_w != 1.0 and y.cut_is_speech.any():
            cw = torch.where(t(y.cut_is_speech), logits.new_tensor(sp_w), logits.new_tensor(1.0))
            cut_loss = (cut_vec * cw).sum() / cw.sum()
        else:
            cut_loss = cut_vec.mean()

    if full_peaks is not None and y.pair_event_idx:
        p_full = full_peaks[t(y.pair_event_idx)]
        c_z = logits[t(y.pair_cut_rows)]
        c_win = t(y.pair_cut_windows)
        c_local = c_z.masked_fill(~c_win, -torch.inf).max(1).values
        c_global = c_z.max(1).values
        c_ref = 0.5 * c_local + 0.5 * c_global
        margin = float(loss_cfg.get("pair_margin", 3.5))
        pair_rank = F.softplus(margin - (p_full - c_ref)).mean()

    pos_term = float(loss_cfg.get("pos_weight", 2.0)) * pos
    comp_term = float(loss_cfg.get("comp_weight", 1.2)) * comp
    comp_hard_term = float(loss_cfg.get("comp_hard_weight", 0.8)) * comp_hard
    full_neg_term = float(loss_cfg.get("full_neg_weight", 0.6)) * full_neg
    amb_term = float(loss_cfg.get("amb_weight", 0.25)) * amb
    aux_term = float(loss_cfg.get("aux_weight", 0.30)) * ce
    cut_term = float(loss_cfg.get("cut_weight", 0.35)) * cut_loss
    pair_term = float(loss_cfg.get("pair_rank_weight", 0.20)) * pair_rank
    spike_term = float(loss_cfg.get("spike_weight", 0.25)) * spike

    total = (
        pos_term
        + comp_term
        + comp_hard_term
        + full_neg_term
        + amb_term
        + aux_term
        + cut_term
        + pair_term
        + spike_term
    )
    tot_val = float(total.detach().item())
    cut_share = float((cut_term + pair_term).detach().item()) / max(1e-12, tot_val)
    stats = {
        "loss": tot_val,
        "pos": float(pos.detach().item()),
        "comp": float(comp.detach().item()),
        "comp_hard": float(comp_hard.detach().item()),
        "full_neg": float(full_neg.detach().item()),
        "amb": float(amb.detach().item()),
        "aux_ce": float(ce.detach().item()),
        "cut": float(cut_loss.detach().item()),
        "pair_rank": float(pair_rank.detach().item()),
        "spike": float(spike.detach().item()),
        "pos_term": float(pos_term.detach().item()),
        "cut_term": float(cut_term.detach().item()),
        "pair_term": float(pair_term.detach().item()),
        "spike_term": float(spike_term.detach().item()),
        "cut_share_frac": cut_share,
        "events": len(y.rows),
        "n_valid_cuts": len(y.cut_valid_rows),
        "n_pairs": len(y.pair_event_idx),
        "aux": len(y.auxiliary),
    }
    if full_peaks is not None:
        stats["peak_full_mean"] = float(full_peaks.detach().mean().item())
        stats["peak_full_min"] = float(full_peaks.detach().min().item())
    if cut_peaks is not None:
        stats["peak_cut_mean"] = float(cut_peaks.detach().mean().item())
    if len(comp_idx):
        mx = logits[t(comp_idx)].detach().max(1).values
        stats["max_comp_mean"] = float(mx.mean().item())
        stats["max_comp_global"] = float(mx.max().item())
    return total, stats


def lr_at_s2(epoch, cfg):
    warm = int(cfg["warmup"])
    if epoch <= warm:
        return float(cfg["peak_lr"]) * epoch / max(1, warm)
    frac = (epoch - warm) / max(1, int(cfg["epochs"]) - warm)
    floor = float(cfg["floor_fraction"])
    return float(cfg["peak_lr"]) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def signature_p18s2(cfg, base_sha: str):
    h = sha256()
    for p in sorted(Path("sentinel/p18").glob("*.py")):
        h.update(p.read_bytes())
    h.update(base_sha.encode())
    h.update(json.dumps(cfg, sort_keys=True).encode())
    return h.hexdigest()


def load_stage1_init(ckpt_path: Path, cfg: dict, device: str, *, expected_sha: str | None = None):
    """Verify SHA-256 and load Stage 1 ema_net + frozen FrontV2."""
    ckpt_path = Path(ckpt_path)
    actual_sha = digest(ckpt_path)
    exp = expected_sha or cfg.get("base_checkpoint_sha256")
    if exp is None and ckpt_path.with_suffix(".sha256").is_file():
        exp = ckpt_path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    if exp is not None and actual_sha != exp:
        raise ValueError(f"Base checkpoint SHA-256 mismatch: got {actual_sha}, expected {exp}")
    if ckpt_path.with_suffix(".sha256").is_file():
        side = ckpt_path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
        if actual_sha != side:
            raise ValueError(f"Base checkpoint sidecar mismatch: {actual_sha} != {side}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if state.get("ema_net") is None:
        raise ValueError("Base checkpoint is missing ema_net")
    net = build_p18_net(cfg).to(device)
    net.load_state_dict(state["ema_net"], strict=True)
    front = FrontV2(power_floor=float(cfg["frontend"].get("power_floor", 1e-6))).to(device)
    front.load_state_dict(state["front"], strict=True)
    front.eval()
    for p in front.parameters():
        p.requires_grad_(False)
    return net, front, actual_sha, state.get("front_stats", {})


class TrainerP18S2:
    def __init__(self, train_split, cfg, base_ckpt: Path, device: str, *, wav_cache=None, expected_sha=None):
        self.cfg = cfg
        self.lcfg = cfg["loss"]
        self.tcfg = cfg.get("train", {})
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
        self.net, self.front, self.base_sha, self.front_stats = load_stage1_init(
            base_ckpt, cfg, device, expected_sha=expected_sha
        )
        self.front_ref = {k: v.detach().cpu().clone() for k, v in self.front.state_dict().items()}
        self.sig = signature_p18s2(cfg, self.base_sha)
        self.draw = DrawP18S2(train_split, cfg, seed=seed, wav_cache=wav_cache)
        self.aug_rng = np.random.default_rng(seed + 555)
        self.ema_decay = float(self.tcfg.get("ema_decay", 0.992))
        self.ema_net = copy.deepcopy(self.net).to(device) if self.ema_decay > 0 else None
        if self.ema_net is not None:
            self.ema_net.load_state_dict(self.net.state_dict(), strict=True)
        self.opt = torch.optim.AdamW(
            self.net.parameters(), lr=lr_at_s2(1, cfg), weight_decay=float(cfg["weight_decay"])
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
        lr = lr_at_s2(epoch, self.cfg)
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
        y = labels_stage2(batch)
        loss, stats = objective_stage2(z, aux, y, self.lcfg)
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
                # Constant EMA decay since Stage 2a starts from converged Stage 1 ema_net.
                update_ema(self.ema_net, self.net, self.ema_decay)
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
            "base_checkpoint_sha256": self.base_sha,
            "signature": self.sig,
            "config": self.cfg,
        }
        tmp = path.with_suffix(".part")
        torch.save(state, tmp)
        tmp.replace(path)
        path.with_suffix(".sha256").write_text(digest(path))


def fit_p18_stage2(
    train_split,
    dev_split,
    cfg,
    base_ckpt: Path,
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
        raise RuntimeError("Phase 1.8 Stage 2a training must run on CUDA GPU only.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer = TrainerP18S2(train_split, cfg, base_ckpt, device, wav_cache=wav_cache)
    cost = estimate_p18(trainer.net)
    if not cost["cold"]["fits_deadline"]:
        raise ValueError(f"Cold cycles {cost['cold']['cycles']} exceed deadline!")
    (out / "budget.json").write_text(json.dumps(cost, indent=2))
    (out / "front_stats.json").write_text(json.dumps(trainer.front_stats, indent=2))

    epochs = int(cfg["epochs"])
    steps = int(cfg["steps"])
    review_eps = set(cfg.get("review", [10, 20, 30, 40, 50]))
    ckpt_every = int(cfg.get("checkpoint_every", 10))
    stage1_target = int(cfg.get("stage1_milestone_target", 85))

    for ep in range(1, epochs + 1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            print(f"BUDGET STOP before epoch {ep}: approaching wall-time cap.", flush=True)
            trainer.save(out / f"budget_stop_ep{ep - 1:02d}.pt")
            break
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
            "lr": lr_at_s2(ep, cfg),
            "metrics": {k: float(np.mean(v)) for k, v in acc.items()},
        }
        trainer.history.append(rec)
        (out / "history.json").write_text(json.dumps(trainer.history, indent=2))
        m = rec["metrics"]
        print(
            f"S2A EP {ep:03d}/{epochs} ({rec['seconds']:.1f}s) lr={rec['lr']:.5f} "
            f"loss={m['loss']:.3f} cut_sh={m['cut_share_frac']:.3f} "
            f"pos={m['pos']:.3f} cut={m['cut']:.3f} pair={m['pair_rank']:.3f} "
            f"spk={m['spike']:.3f} comp={m['comp']:.3f} aux={m['aux_ce']:.3f} | "
            f"pkF={m.get('peak_full_mean', 0):.2f} pkC={m.get('peak_cut_mean', 0):.2f} "
            f"mxCmp={m.get('max_comp_global', 0):.2f} vcut={m.get('n_valid_cuts', 0):.1f}",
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
                "stage1_met": rep["stage1_milestone_met"],
                "best_fa_le_1": rep["best_fa_le_1"],
            })
    return trainer.reviews
