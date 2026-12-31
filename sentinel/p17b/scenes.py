"""Phase 1.7b training audio generator aligned to continuous acoustic conditions.

Training role only (zero dev/cal/test access). Preserves fixed V2 split verification.
"""

import functools
import json
import operator
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from sentinel.data import BACKGROUND
from sentinel.p11.bench import bounds, tapered
from sentinel.p13.data import component, encode, rms
from sentinel.p14.core import TARGET, WORDS
from sentinel.p17.decode import FIRST
from sentinel.p17.scenes import LAST_OTHER, N, check_snr, clear_window

KINDS = ("single", "pair", "interrupt", "overlap", "transient", "late", "fragment")
CONTEXTS = ("silence", "noise", "speech")


def _time_scale(x, rate):
    """Resample the active speech span symmetrically by `rate` (>1 faster, <1 slower)."""
    a, b = bounds(x)
    pad = 160
    s0, s1 = max(0, a - pad), min(len(x), b + pad)
    seg = x[s0:s1]
    if len(seg) < 16 or abs(rate - 1.0) < 1e-4:
        return x
    n_dst = max(16, round(len(seg) / rate))
    idx = np.linspace(0, len(seg) - 1, n_dst)
    y = np.interp(idx, np.arange(len(seg)), seg).astype(np.float32)
    out = np.zeros(len(x), dtype=np.float32)
    if n_dst >= len(x):
        start = (n_dst - len(x)) // 2
        out[:] = y[start : start + len(x)]
    else:
        left = (len(x) - n_dst) // 2
        out[left : left + n_dst] = y
    return out


def quality_p17b(x, a, b, removed, *, relaxed=True, soft_tail=False):
    """Verify removed energy for cut twins; soft_tail mode keeps faint /n/ cuts matching fragments.py."""
    reasons = []
    if not relaxed and not soft_tail:
        if a == 0 or b >= len(x):
            reasons.append("censored")
        if abs(x).max() >= 32767 / 32768:
            reasons.append("clipped")
    split = b - removed
    min_rem = 320 if soft_tail else (800 if relaxed else 1600)
    if split <= a:
        reasons.append("empty")
    elif split - a < min_rem or rms(x[a:split]) < (0.0005 if soft_tail else 0.0015):
        reasons.append("short")
    tail = x[max(a, split) : b]
    if soft_tail:
        # Match p14/fragments.py: only reject zero-energy removals (no energy-ratio bias against soft /n/).
        if not len(tail) or rms(tail) <= 1e-6:
            reasons.append("weak")
        return reasons
    min_rms_frac = 0.08 if relaxed else 0.20
    min_energy_frac = 0.012 if relaxed else 0.05
    min_tail_rms = 0.001 if relaxed else 0.002
    if (
        not len(tail)
        or rms(tail) < max(min_tail_rms, min_rms_frac * rms(x[a:b]))
        or np.sum(tail**2) < min_energy_frac * np.sum(x[a:b] ** 2)
    ):
        reasons.append("weak")
    return reasons


@dataclass
class Stream:
    pcm: np.ndarray
    scene: str
    snr: str
    context: str = ""
    pair: int | None = None
    pair_valid: bool = True
    kind_group: str = "full"  # "full", "cut", "comp", "amb"
    gain: float = 1.0
    targets: tuple = ()
    ends: tuple = ()
    cuts: tuple = ()
    competitors: tuple = ()
    measured: tuple = ()
    auxiliary: tuple | None = None  # (tick, class)


class DrawB:
    """Configurable train-only continuous stream sampler with optional RAM WAV cache."""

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
            ref = json.loads(Path("results/phase1_3/partitions.json").read_text())[
                "train"
            ]
            if sha256("\n".join(sorted(all_paths)).encode()).hexdigest() != ref[
                "files_sha"
            ] or set(train.noise) != set(ref["noise"]):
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

    def source(self, target=False, max_duration=16000, unfiltered=False):
        g = int(target)
        relaxed = bool(self.scfg.get("quality_relax", True))
        soft_tail = bool(self.scfg.get("soft_tail_cuts", False))
        cut_lo = int(self.scfg.get("cut_min_samples", 1200))
        cut_hi = int(self.scfg.get("cut_max_samples", 4800))
        min_rem = int(self.scfg.get("min_remaining_samples", 800))
        for _ in range(512):
            if not self.order[g]:
                self.order[g] = self.rng.permutation(list(self.groups[g])).tolist()
            names = self.groups[g][self.order[g].pop()]
            path = names[self.rng.integers(len(names))]
            x = self._read(path)
            sp_prob = float(self.scfg.get("speed_perturb_prob", 0.0))
            if sp_prob > 0.0 and self.rng.random() < sp_prob:
                sp_lo, sp_hi = self.scfg.get("speed_perturb_range", [0.80, 1.25])
                rate = float(self.rng.uniform(sp_lo, sp_hi))
                x = _time_scale(x, rate)
            a, b = bounds(x)
            if unfiltered and target:
                if b - a < 800 or b - a > max_duration or rms(x[a:b]) < 0.001:
                    self.count["duration_or_silent"] += 1
                    continue
                return path, tapered(x), a, b, 0
            if (
                b - a > max_duration
                or b - a < (min_rem + 400 if target else 800)
                or rms(x[a:b]) < (0.0005 if soft_tail else 0.0015)
                or (target and not soft_tail and bounds(tapered(x)) != (a, b))
            ):
                self.count["duration_or_silent"] += 1
                continue
            xt = tapered(x)
            if target and soft_tail:
                a, b = bounds(xt)
                if b - a < min_rem + 400 or b - a > max_duration or rms(xt[a:b]) < 0.0005:
                    self.count["duration_or_silent"] += 1
                    continue
            cut = 0
            if target:
                hi = min(cut_hi, b - a - min_rem)
                if hi < cut_lo:
                    lo_eff = max(320 if soft_tail else 800, hi)
                    if lo_eff > b - a - min_rem:
                        self.count["excluded_short"] += 1
                        continue
                    cut = lo_eff
                else:
                    s_prob = float(self.scfg.get("short_cut_prob", 0.0))
                    if s_prob > 0 and self.rng.random() < s_prob:
                        s_lo, s_hi = self.scfg.get("short_cut_range", [1500, 2600])
                        eff_lo = max(cut_lo, int(s_lo))
                        eff_hi = min(hi, int(s_hi))
                        if eff_lo <= eff_hi:
                            cut = int(self.rng.integers(eff_lo, eff_hi + 1))
                        else:
                            cut = int(self.rng.integers(cut_lo, hi + 1))
                    else:
                        cut = int(self.rng.integers(cut_lo, hi + 1))
                issues = quality_p17b(xt if soft_tail else x, a, b, cut, relaxed=relaxed, soft_tail=soft_tail)
                if issues:
                    self.count.update("excluded_" + s for s in issues)
                    continue
            return path, xt, a, b, cut
        raise ValueError("insufficient unambiguous training speech")

    def bed(self, snr):
        name, _, x = self.train.sample_noise(self.rng, N)
        self.count["bed_" + name] += 1
        if rms(x) < 1e-8:
            raise ValueError("silent bed")
        tape = x.astype(float) * (0.012 * 10 ** self.rng.uniform(-0.3, 0.3) / rms(x))
        return np.zeros(N) if snr == "clean" else tape.copy(), tape

    def condition(self):
        return str(self.rng.choice(self.cfg["conditions"], p=self.cfg["probabilities"]))

    def competitor(
        self, mix, bed, snr, records, *, onset=None, end=None, fragment=False, gain_override=None
    ):
        limit = LAST_OTHER - onset if onset is not None else min(16000, end)
        p, x, a, b, _ = self.source(max_duration=limit)
        if fragment:
            b = a + max(400, (b - a) // 2)
        start = onset if onset is not None else end - (b - a)
        stop = start + b - a
        if not 0 <= start < stop <= LAST_OTHER:
            raise ValueError("insufficient competitor tail")
        speech = tapered(x[a:b]) if b - a >= 80 else x[a:b]
        bg = bed[start:stop]
        if gain_override is not None:
            factor = float(gain_override)
        elif snr == "clean":
            factor = 10 ** self.rng.uniform(-0.3, 0.3)
        else:
            factor = 10 ** (float(snr) / 20) * rms(bg) / max(1e-10, rms(speech))
        mix[start:stop] += factor * speech
        records.append((start, stop, p))

    def _safe_snr(self, regions, snr, scale, full, cut, base):
        if snr == "clean" or not regions:
            return scale, ()
        try:
            return check_snr(regions, snr, scale)
        except ValueError:
            peak = max(abs(part).max() for pair in regions for part in pair)
            if peak * scale > 1.0:
                s2 = float(0.98 / peak)
                try:
                    return check_snr(regions, snr, s2)
                except ValueError:
                    scale = s2
            s2 = min(scale, 0.90)
            return s2, tuple(
                float(20 * np.log10(max(1e-10, rms(s * s2)) / max(1e-10, rms(n * s2))))
                for s, n in regions
            )

    def _render_probe_continued(self):
        """Match the fragments.py continued acoustic style: digital-zero bed + follower word."""
        r = self.rng
        target = self.source(target=True)
        _path, x, a, b, n = target
        if bool(self.scfg.get("probe_continued_no_onset_taper", False)):
            x = getattr(self, "_last_raw", x)
        lo_g, hi_g = self.scfg.get("probe_follower_range", [0.30, 0.80])
        end = int(r.integers(FIRST, min(29696, LAST_OTHER - 3200) + 1))
        base = np.zeros(N, dtype=np.float64)
        others = []
        p_other, ox, oa, _ob, _ = self.source(max_duration=min(16000, LAST_OTHER - end))
        talk = ox[oa:].copy()
        if len(talk) >= 80:
            talk[:80] *= np.linspace(0, 1, 80)
        take = min(len(talk), N - end)
        follower_gain = float(r.uniform(lo_g, hi_g))
        base[end : end + take] += talk[:take] * follower_gain
        others.append((end, end + take, p_other))

        level = float(10 ** r.uniform(-0.3, 0.3))
        full, cut = base.copy(), base.copy()
        for dst, removed in ((full, 0), (cut, n)):
            width = b - removed
            seg = x[:width].copy()
            fade = min(80, len(seg))
            if fade:
                seg[-fade:] *= np.linspace(1, 0, fade)
            start = end - width
            if start < 0:
                seg = seg[-start:]
                start = 0
            dst[start : start + len(seg)] += seg * level
        scale = min(1.0, 0.98 / max(1e-12, abs(full).max(), abs(cut).max(), abs(base).max()))
        pair_id = self.index
        self.index += 1
        shared = {
            "scene": "probe_continued",
            "snr": "clean",
            "context": "speech",
            "pair": pair_id,
            "pair_valid": True,
            "gain": scale,
            "targets": (_path,),
            "competitors": tuple(others),
        }
        aux = clear_window(end - b + a, end, TARGET)
        return (
            Stream(encode(full, self.count, "full", scale), kind_group="full", ends=(end,), auxiliary=aux, **shared),
            Stream(encode(cut, self.count, "cut", scale), kind_group="cut", **shared),
        )

    def paired(self, kind, context, end=None):
        r = self.rng
        if context == "speech" and kind in ("single", "late", "fragment") and r.random() < float(
            self.scfg.get("probe_continued_prob", 0.50)
        ):
            return self._render_probe_continued()

        snr = self.condition()
        bed, tape = self.bed(snr)
        targets = [self.source(True)]
        gap = 0
        if kind == "pair":
            max_gap = LAST_OTHER - 6400 - FIRST if context == "speech" else 18560
            targets.append(self.source(True, max_duration=max_gap - 320))
            gap = max(
                int(r.integers(10400, min(14560, max_gap) + 1)),
                targets[1][3] - targets[1][2] + 320,
            )
        if end is None:
            hi = 29696 if context == "speech" else 40960
            if kind == "pair":
                end = int(r.integers(FIRST, max(FIRST, hi - gap) + 1))
            else:
                end = int(r.integers(hi - 2047 if kind == "late" else FIRST, hi + 1))
        ends = (end, end + gap) if kind == "pair" else (end,)
        onset = end - targets[0][3] + targets[0][2]
        last = ends[-1]
        if kind == "overlap" and onset >= LAST_OTHER - 1280:
            shift = onset - (LAST_OTHER - 1920)
            onset -= shift
            end -= shift
            last = end
            ends = (end,)
        if context != "speech":
            after = np.zeros_like(bed) if context == "silence" else tape
            alpha = np.minimum(1.0, np.arange(N - last) / 80)
            bed[last:] += (after[last:] - bed[last:]) * alpha
        base = bed.copy()
        others = []
        if kind in ("interrupt", "fragment"):
            self.competitor(
                base, bed, snr, others,
                end=max(6400, min(LAST_OTHER, end - 960, onset + 1280)),
                fragment=kind == "fragment",
            )
        elif kind == "overlap":
            if r.random() < float(self.scfg.get("overlap_past_end_prob", 0.50)):
                past = int(r.integers(0, int(self.scfg.get("overlap_past_max", 4800)) + 1))
                ov_end = min(LAST_OTHER, max(6400, end + past))
            else:
                ov_end = min(end - 320, LAST_OTHER)
            self.competitor(base, bed, snr, others, end=ov_end)
        elif kind == "transient":
            t = max(0, onset - 3200)
            base[t : t + 3200] += r.normal(0, 0.06, 3200) * np.hanning(3200)
        if context == "speech":
            self.competitor(base, bed, snr, others, onset=last)

        full, cut = base.copy(), base.copy()
        regions = []
        always_splice = bool(self.scfg.get("always_splice_pairs", False))
        splice = always_splice or context == "speech" or r.random() < 0.5
        for t, (_path, x, a, b, n) in zip(ends, targets, strict=True):
            offset = t - b
            noise = np.pad(bed[offset : offset + 16000], (0, max(0, offset + 16000 - N)))
            y, lo, hi, valid = component(x, noise, snr, 10 ** r.uniform(-0.3, 0.3))
            if (lo, hi) != (a, b):
                if not bool(self.scfg.get("soft_tail_cuts", False)):
                    raise ValueError("unreliable local support")
                a, b = lo, hi
                n = min(n, max(0, b - a - 160))
            if valid and splice:
                active = y[a:b].copy()
                fade = min(80, len(active))
                if fade:
                    active[-fade:] *= np.linspace(1, 0, fade)
                y *= rms(y[a:b]) / max(1e-10, rms(active))
            for dst, removed in ((full, 0), (cut, n)):
                width = b - removed
                if removed or splice:
                    seg = y[:width].copy()
                    seg[-80:] *= np.linspace(1, 0, 80)
                else:
                    seg = y[: min(len(y), N - offset)]
                if valid and not removed:
                    regions.append((seg[a:b], noise[a:b]))
                start = t - width
                dst[start : start + len(seg)] += seg
        scale = min(1.0, 0.98 / max(1e-12, *(abs(v).max() for v in (full, cut, base))))
        scale, measured = self._safe_snr(regions, snr, scale, full, cut, base)

        pair_id = self.index
        self.index += 1
        lcfg = self.cfg.get("loss", {})
        aux_noisy = bool(lcfg.get("aux_include_noisy_targets", True))
        aux_all = bool(lcfg.get("aux_include_all_kinds", False))
        ok_kind = (
            kind in ("single", "late", "interrupt", "overlap", "transient", "fragment")
            if aux_all
            else kind in ("single", "late")
        )
        aux = (
            clear_window(onset, end, TARGET)
            if ok_kind and (aux_noisy or not others)
            else None
        )
        shared = {
            "scene": kind,
            "snr": snr,
            "context": context,
            "pair": pair_id,
            "pair_valid": True,
            "gain": scale,
            "targets": tuple(v[0] for v in targets),
            "competitors": tuple(others),
        }
        return (
            Stream(
                encode(full, self.count, "full", scale),
                kind_group="full",
                ends=ends,
                measured=tuple(measured),
                auxiliary=aux,
                **shared,
            ),
            Stream(
                encode(cut, self.count, "cut", scale),
                kind_group="cut",
                **shared,
            ),
        )

    def unfiltered_full(self, kind, context):
        """Expose full-only positives to unfiltered marvin sources (no paired cut label)."""
        r = self.rng
        snr = self.condition()
        bed, tape = self.bed(snr)
        path, x, a, b, _ = self.source(target=True, unfiltered=True)
        hi = min(29696, LAST_OTHER - 6400) if context == "speech" else 40960
        end = int(r.integers(hi - 2047 if kind == "late" else FIRST, max(FIRST, hi) + 1))
        onset = end - b + a
        if context != "speech":
            after = np.zeros_like(bed) if context == "silence" else tape
            alpha = np.minimum(1.0, np.arange(N - end) / 80)
            bed[end:] += (after[end:] - bed[end:]) * alpha
        mix = bed.copy()
        others = []
        if context == "speech" and end <= LAST_OTHER - 6400:
            self.competitor(mix, bed, snr, others, onset=end)
        elif kind == "overlap" and onset < LAST_OTHER - 1280:
            past = int(r.integers(0, int(self.scfg.get("overlap_past_max", 4800)) + 1))
            self.competitor(mix, bed, snr, others, end=min(LAST_OTHER, max(6400, end + past)))
        offset = end - b
        noise = np.pad(bed[max(0, offset) : max(0, offset) + 16000], (max(0, -offset), max(0, offset + 16000 - N)))
        y, lo, hi_b, _ = component(x, noise, snr, 10 ** r.uniform(-0.3, 0.3))
        if (lo, hi_b) != (a, b):
            y = x * (10 ** r.uniform(-0.3, 0.3))
        start = max(0, offset)
        seg = y[max(0, -offset) : max(0, -offset) + min(len(y) - max(0, -offset), N - start)]
        mix[start : start + len(seg)] += seg
        scale = min(1.0, 0.98 / max(1e-12, abs(mix).max()))
        pair_id = self.index
        self.index += 1
        aux = clear_window(onset, end, TARGET) if not others else None
        return Stream(
            encode(mix, self.count, "full", scale),
            scene="unfiltered_" + kind,
            snr=snr,
            context=context,
            pair=pair_id,
            pair_valid=False,
            kind_group="full",
            gain=scale,
            targets=(path,),
            ends=(end,),
            competitors=tuple(others),
            auxiliary=aux,
        )

    def negative(self, i):
        if i >= 24:
            silence = i % 4 == 0
            bed = self.bed("clean" if silence else "ambient")[0]
            return Stream(
                encode(bed, self.count, "ambient"),
                "silence" if silence else "ambient",
                "none",
                kind_group="amb",
            )
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        others = []
        u = self.rng.random()
        p_single = float(self.scfg.get("neg_single_prob", 0.34))
        p_pair = float(self.scfg.get("neg_pair_prob", 0.33))
        aux = None
        if u < p_single:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self.competitor(mix, bed, snr, others, end=end)
            a, b, path = others[0]
            aux = clear_window(a, b, WORDS.index(path.split("/")[0]))
        elif u < p_single + p_pair:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self.competitor(mix, bed, snr, others, end=end)
            a = others[0][0]
            proposed = a + int(self.rng.integers(-2000, 1601))
            self.competitor(
                mix, bed, snr, others, end=min(LAST_OTHER, max(6400, proposed))
            )
        else:
            # Sequential 3-4 word burst matching W2/W3 multi-word cadence.
            lo_w, hi_w = self.scfg.get("seq_burst_words", [3, 4])
            g_lo, g_hi = self.scfg.get("seq_gap_range", [800, 8800])
            n_words = int(self.rng.integers(lo_w, hi_w + 1))
            cursor = int(self.rng.integers(0, 4800))
            for _ in range(n_words):
                remain = LAST_OTHER - cursor
                if remain < 8000:
                    break
                p, x, a, b, _ = self.source(max_duration=min(16000, remain))
                stop = cursor + (b - a)
                if stop > LAST_OTHER:
                    break
                speech = tapered(x[a:b]) if b - a >= 80 else x[a:b]
                bg = bed[cursor:stop]
                factor = (
                    10 ** self.rng.uniform(-0.3, 0.3)
                    if snr == "clean"
                    else 10 ** (float(snr) / 20) * rms(bg) / max(1e-10, rms(speech))
                )
                mix[cursor:stop] += factor * speech
                others.append((cursor, stop, p))
                cursor = stop + int(self.rng.integers(g_lo, g_hi + 1))
            if not others:
                end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
                self.competitor(mix, bed, snr, others, end=end)
        return Stream(
            encode(mix, self.count, "speech"),
            "other",
            snr,
            kind_group="comp",
            competitors=tuple(others),
            auxiliary=aux,
        )

    def batch(self):
        unfilt_p = float(self.scfg.get("unfiltered_full_prob", 0.20))
        fulls, cuts = [], []
        for _ in range(16):
            kind = KINDS[self.index % 7]
            ctx = CONTEXTS[self.index % 3]
            if unfilt_p > 0 and self.rng.random() < unfilt_p:
                fulls.append(self.unfiltered_full(kind, ctx))
                # Keep exactly 16 valid cut streams by sampling a paired cut separately.
                _, c_stream = self.paired(kind, ctx)
                c_stream.pair_valid = False  # Don't pair with the unfiltered full stream.
                cuts.append(c_stream)
            else:
                f_stream, c_stream = self.paired(kind, ctx)
                fulls.append(f_stream)
                cuts.append(c_stream)
        batch = fulls + cuts + [self.negative(i) for i in range(32)]
        for s in batch:
            self.count["scene_" + s.scene] += 1
            self.count["snr_" + s.snr] += 1
            self.count["context_" + (s.context or "none")] += 1
            self.count["events"] += len(s.ends)
        return batch
