"""Phase 1.8 recognition-first training scene generator (train partition only).

Fixes compared to sentinel/p17 & sentinel/p17b:
- Eliminates artificial digital-zero noise drop at t = end (RC-3).
- Removes aggressive cut-quality filtering so Stage 1 sees long (>=800 ms),
  short (250-350 ms), censored, and weak-tail MARVINs just like deployment (RC-5).
- Includes realistic negative-SIR speaker overlaps (SIR down to -6 dB) and
  hard-confusable multi-word bursts (W2/W3 cadence).
- Keeps strict V2 split verification and zero dev/cal/test leakage.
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
from sentinel.p17.scenes import LAST_OTHER, N, check_snr

RING_OFFSET = 0  # Full 16,384-sample ring -> 63 Mel frames (1,008 ms).
KINDS = ("single", "pair", "interrupt", "overlap", "transient", "late", "fragment")


def clear_window_p18(a: int, b: int, label: int):
    """Return (tick_idx, class_id) if utterance [a, b] lies cleanly inside a 63-frame tick."""
    # Tick i covers samples [2048*i, 16384 + 2048*i].
    step = 2048
    i = max(0, (b + step - 1 - FIRST) // step)
    t = FIRST + i * step
    if t - FIRST <= a and t <= N and t <= b + 4096:
        return (i, label)
    return None


@dataclass
class StreamP18:
    pcm: np.ndarray
    scene: str
    snr: str
    group: str  # "pos", "comp", "amb"
    gain: float = 1.0
    targets: tuple = ()
    ends: tuple = ()
    competitors: tuple = ()
    auxiliary: tuple | None = None  # (tick, class_id) in 0..34, clean single-word only


class DrawP18:
    """Train-only continuous 49,152-sample stream sampler for Stage 1 recognition."""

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
        """Draw a real training recording with speaker cycling.

        Does NOT drop censored, long (>=800 ms), short (<350 ms), or weak-tail
        MARVIN recordings so Stage 1 covers the full acoustic distribution.
        """
        g = int(target)
        min_dur = int(self.scfg.get("min_source_samples", 640))  # 40 ms floor only for broken empty files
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
            return path, tapered(x), a, b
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
        p, x, a, b = self.source(max_duration=limit)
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

    def positive(self, kind: str):
        r = self.rng
        snr = self.condition()
        # Continuous noise bed across the ENTIRE stream (no artificial drop to zero at end!).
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

        others = []
        # Optional continuous speech follower (matches continuous streams; NO digital-zero bed!)
        has_follower = r.random() < float(self.scfg.get("follower_prob", 0.30))
        if has_follower and ends[-1] <= LAST_OTHER - 4800:
            self._add_competitor(mix, bed, snr, others, onset=ends[-1])

        if kind in ("interrupt", "fragment"):
            self._add_competitor(
                mix, bed, snr, others,
                end=max(6400, min(LAST_OTHER, end - 960, onset + 1280)),
                fragment=(kind == "fragment"),
            )
        elif kind == "overlap":
            # Realistic overlap including past-end and controllable interferer level.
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
        for t_end, (_path, x, a, b) in zip(ends, targets, strict=True):
            offset = t_end - b
            seg_len = min(len(x), N - max(0, offset))
            src_start = max(0, -offset)
            dst_start = max(0, offset)
            noise = np.pad(
                bed[dst_start : dst_start + 16000],
                (src_start, max(0, 16000 - src_start - min(16000 - src_start, N - dst_start))),
            )[:16000]
            gain_rnd = float(10 ** r.uniform(-0.3, 0.3))
            y, lo, hi_b, valid = component(x, noise, snr, gain_rnd)
            if (lo, hi_b) != (a, b):
                # Fallback preserves full clip without raising on extreme bounds().
                y = x.astype(float) * gain_rnd
                valid = False
            seg = y[src_start : src_start + seg_len - src_start]
            dst_end = min(N, dst_start + len(seg))
            mix[dst_start:dst_end] += seg[: dst_end - dst_start]
            if valid and snr != "clean" and b <= seg_len:
                regions.append((y[a:b], noise[a:b]))

        scale = min(1.0, 0.98 / max(1e-12, float(np.abs(mix).max())))
        if snr != "clean" and regions:
            try:
                scale, _ = check_snr(regions, snr, scale)
            except ValueError:
                peak = max(float(np.abs(p).max()) for pair in regions for p in pair)
                if peak * scale > 1.0:
                    scale = float(0.98 / peak)

        # Clean auxiliary 35-class supervision: ONLY unobstructed single/late target windows!
        aux = (
            clear_window_p18(onset, end, TARGET)
            if kind in ("single", "late") and not others
            else None
        )
        self.index += 1
        return StreamP18(
            pcm=encode(mix, self.count, "pos", scale),
            scene=kind,
            snr=snr,
            group="pos",
            gain=scale,
            targets=tuple(t[0] for t in targets),
            ends=ends,
            competitors=tuple(others),
            auxiliary=aux,
        )

    def negative(self, idx: int, n_amb: int = 8):
        if idx < n_amb:
            # Keep small fraction pure silence; majority real ambient noise beds.
            is_sil = idx == 0
            bed, _ = self.bed("clean" if is_sil else "ambient")
            return StreamP18(
                pcm=encode(bed, self.count, "amb"),
                scene="silence" if is_sil else "ambient",
                snr="none",
                group="amb",
            )
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        others = []
        u = self.rng.random()
        aux = None
        if u < 0.34:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a, b, path = others[0]
                aux = clear_window_p18(a, b, WORDS.index(path.split("/")[0]))
        elif u < 0.67:
            end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
            self._add_competitor(mix, bed, snr, others, end=end)
            if others:
                a = others[0][0]
                proposed = a + int(self.rng.integers(-2000, 1601))
                self._add_competitor(mix, bed, snr, others, end=min(LAST_OTHER, max(6400, proposed)))
        else:
            # Continuous 3-5 word stream mimicking W2/W3 multi-word cadence.
            n_words = int(self.rng.integers(3, 6))
            cursor = int(self.rng.integers(0, 4800))
            for _ in range(n_words):
                remain = LAST_OTHER - cursor
                if remain < 8000:
                    break
                p, x, a, b = self.source(max_duration=min(16000, remain))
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
        return StreamP18(
            pcm=encode(mix, self.count, "comp"),
            scene="other",
            snr=snr,
            group="comp",
            competitors=tuple(others),
            auxiliary=aux,
        )

    def batch(self):
        bs = int(self.cfg.get("batch", 64))
        n_pos = int(self.scfg.get("batch_pos", 24))
        n_amb = int(self.scfg.get("batch_amb", 6))
        n_neg = bs - n_pos
        pos_streams = [
            self.positive(KINDS[(self.index + k) % len(KINDS)])
            for k in range(n_pos)
        ]
        neg_streams = [self.negative(i, n_amb=n_amb) for i in range(n_neg)]
        batch = pos_streams + neg_streams
        for s in batch:
            self.count["scene_" + s.scene] += 1
            self.count["snr_" + s.snr] += 1
            self.count["group_" + s.group] += 1
            self.count["events"] += len(s.ends)
        return batch
