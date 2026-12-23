"""Continuous training PCM. The only clocks here are absolute sample offsets."""

import functools
import json
import operator
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from sentinel.data import BACKGROUND, Split, partition
from sentinel.data import pcm as read_pcm
from sentinel.download import digest
from sentinel.p11.bench import bounds, reserve, tapered
from sentinel.p12.scenes import check_segments
from sentinel.p13.data import component, encode, pcm, rms
from sentinel.p14.core import TARGET, WORDS

from .decode import FIRST, STEP

CFG = yaml.safe_load(Path("configs/phase1_7.yaml").read_text())
N = CFG["samples"]
LAST_OTHER = N - 12288
KINDS = ("single", "pair", "interrupt", "overlap", "transient", "late", "fragment")
CONTEXTS = ("silence", "noise", "speech")


def partitions(root, dev=False):
    """Check every role by name. Decode only the requested roles' noise."""
    spec = Path("results/phase1_3/partitions.json")
    if digest(spec) != CFG["splits"]:
        raise ValueError("reference partition digest")
    expected = json.loads(spec.read_text())
    check_segments(expected)
    table = partition(root)
    table["role"] = reserve(table)
    parts = {}
    if set(table.role) != set(expected) or len(table) != 105829:
        raise ValueError("incomplete V2")
    for role, df in table.groupby("role"):
        ref = expected[role]
        if (
            sha256("\n".join(sorted(df.path)).encode()).hexdigest() != ref["files_sha"]
            or df.speaker.nunique() != ref["speakers"]
        ):
            raise ValueError(f"{role} membership")
        if role != "train" and not (dev and role == "dev"):
            continue
        noise = {}
        for name, info in ref["noise"].items():
            path = root / "_background_noise_" / (name + ".wav")
            if digest(path) != info["sha"]:
                raise ValueError("background checksum")
            noise[name] = read_pcm(path, 16000)[info["start"] : info["end"]]
            if len(noise[name]) != info["end"] - info["start"]:
                raise ValueError("truncated noise")
        parts[role] = Split(
            root, 16000, [df.path[df.label == i].tolist() for i in (0, 1)], noise
        )
    return parts


def verify_audio(parts):
    """Sorted relative name + SHA256 of each original WAV, by authorized role."""
    from concurrent.futures import ThreadPoolExecutor

    expected = {
        "train": "2917af0adc13e3c5591ee0af5c7137dbfe232db88684027e8bfff1235712c6da",
        "dev": "9083ee42a7cd69332c5237ec2bcfe13eaffe73bde88a4234ef93924f41f79da0",
    }
    verified = {}
    for role, part in parts.items():
        if role not in expected:
            raise ValueError("unauthorized role")
        h = sha256()

        def record(path, root=part.root):
            return (path + digest(root / path)).encode()

        with ThreadPoolExecutor(8) as pool:
            for name in pool.map(
                record, sorted(functools.reduce(operator.iadd, part.words, []))
            ):
                h.update(name)
        if h.hexdigest() != expected[role]:
            raise ValueError("changed waveform manifest")
        verified[role] = h.hexdigest()
    return verified


def quality(x, a, b, removed):
    """Conservative train-only proxy. Reject ambiguous pairs before batching."""
    reasons = []
    if a == 0 or b >= len(x):
        reasons.append("censored")
    if abs(x).max() >= 32767 / 32768:
        reasons.append("clipped")
    split = b - removed
    if split <= a:
        reasons.append("empty")
    elif split - a < 1600 or rms(x[a:split]) < 0.002:
        reasons.append("short")
    tail = x[max(a, split) : b]
    if (
        not len(tail)
        or rms(tail) < max(0.002, 0.20 * rms(x[a:b]))
        or np.sum(tail**2) < 0.05 * np.sum(x[a:b] ** 2)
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
    gain: float = 1.0
    targets: tuple = ()
    ends: tuple = ()
    cuts: tuple = ()
    competitors: tuple = ()
    removed: np.ndarray | None = None
    measured: tuple = ()
    auxiliary: tuple | None = None  # (tick, class), clear examples only


def clear_window(a, b, label):
    i = max(0, (b + STEP - 1 - FIRST) // STEP)
    t = FIRST + i * STEP
    return (i, label) if t - 14592 <= a and t <= N and t <= b + 4096 else None


def check_snr(regions, snr, scale):
    """Preserve valid renders. Retry a clipped component with common headroom."""

    def measure(gain):
        return [
            float(20 * np.log10(rms(pcm(speech * gain)) / rms(pcm(noise * gain))))
            for speech, noise in regions
        ]

    def valid(values):
        return all(np.isfinite(db) and abs(db - float(snr)) <= 0.25 for db in values)

    measured = measure(scale)
    if valid(measured):
        return scale, measured
    # Cancellation can hide a high peak in the mixed signal, although one
    # isolated reference clips when converted to PCM for the SNR check.
    peak = max(abs(part).max() for pair in regions for part in pair)
    if peak * scale > 1.0:
        scale = float(0.98 / peak)
        measured = measure(scale)
        if valid(measured):
            return scale, measured
    raise ValueError("invalid post-PCM SNR")


class Draw:
    """Uniform shuffled speaker cycles, then a random recording for that voice."""

    def __init__(self, train, seed):
        self.groups = [defaultdict(list), defaultdict(list)]
        for p in functools.reduce(operator.iadd, train.words, []):
            word, name = p.split("/")
            self.groups[int(word == "marvin")][name.split("_nohash_")[0]].append(p)
        if not set(train.noise) <= set(BACKGROUND["train"]) or not all(self.groups):
            raise ValueError("training sources only")
        if train.root is not None:
            ref = json.loads(Path("results/phase1_3/partitions.json").read_text())[
                "train"
            ]
            if sha256(
                "\n".join(
                    sorted(functools.reduce(operator.iadd, train.words, []))
                ).encode()
            ).hexdigest() != ref["files_sha"] or set(train.noise) != set(ref["noise"]):
                raise ValueError("unexpected training split")
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.order = [[], []]
        self.count = Counter()
        self.index = 0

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
        g = int(target)
        for _ in range(256):
            if not self.order[g]:
                self.order[g] = self.rng.permutation(list(self.groups[g])).tolist()
            names = self.groups[g][self.order[g].pop()]
            path = names[self.rng.integers(len(names))]
            x = self.train.read(path, 16000)
            a, b = bounds(x)
            if (
                b - a > max_duration
                or b - a < 800
                or rms(x[a:b]) < 0.002
                or (target and bounds(tapered(x)) != (a, b))
            ):
                self.count["duration_or_silent"] += 1
                continue
            cut = 0
            if target:
                cut = int(
                    self.rng.integers(1600, max(1600, min(4000, b - a - 1600)) + 1)
                )
                issues = quality(x, a, b, cut)
                if issues:
                    self.count.update("excluded_" + s for s in issues)
                    continue
            return path, tapered(x), a, b, cut
        raise ValueError("insufficient unambiguous training speech")

    def bed(self, snr):
        name, _, x = self.train.sample_noise(self.rng, N)
        self.count["bed_" + name] += 1
        if rms(x) < 1e-8:
            raise ValueError("silent bed")
        tape = x.astype(float) * (0.012 * 10 ** self.rng.uniform(-0.3, 0.3) / rms(x))
        return np.zeros(N) if snr == "clean" else tape.copy(), tape

    def condition(self):
        return str(self.rng.choice(CFG["conditions"], p=CFG["probabilities"]))

    def competitor(
        self, mix, bed, snr, records, *, onset=None, end=None, fragment=False
    ):
        limit = LAST_OTHER - onset if onset is not None else min(16000, end)
        p, x, a, b, _ = self.source(max_duration=limit)
        if fragment:
            b = a + (b - a) // 2
        start = onset if onset is not None else end - (b - a)
        stop = start + b - a
        if not 0 <= start < stop <= LAST_OTHER:
            raise ValueError("insufficient competitor tail")
        # Match the active interval, even for an immediate speech splice.
        speech = tapered(x[a:b]) if b - a >= 80 else x[a:b]
        bg = bed[start:stop]
        factor = (
            10 ** self.rng.uniform(-0.3, 0.3)
            if snr == "clean"
            else 10 ** (float(snr) / 20) * rms(bg) / max(1e-10, rms(speech))
        )
        mix[start:stop] += factor * speech
        records.append((start, stop, p))

    def paired(self, kind, context, end=None):
        r = self.rng
        snr = self.condition()
        bed, tape = self.bed(snr)
        targets = [self.source(True)]
        gap = 0
        if kind == "pair":
            # Reserve at least 400 ms of speech before the 768 ms tail.
            max_gap = LAST_OTHER - 6400 - FIRST if context == "speech" else 18560
            targets.append(self.source(True, max_duration=max_gap - 320))
            gap = max(
                int(r.integers(10400, min(14560, max_gap) + 1)),
                targets[1][3] - targets[1][2] + 320,
            )
        if end is None:
            hi = 29696 if context == "speech" else 40960
            if kind == "pair":
                # Second onset must follow the first end. Keep its entire pool.
                end = int(r.integers(FIRST, max(FIRST, hi - gap) + 1))
            else:
                end = int(r.integers(hi - 2047 if kind == "late" else FIRST, hi + 1))
        if kind == "pair":
            ends = (end, end + gap)
        else:
            ends = (end,)
        if ends[0] < FIRST or ends[-1] > N - 8192:
            raise ValueError("incomplete target context")
        onset = end - targets[0][3] + targets[0][2]
        last = ends[-1]
        if context == "speech" and last > LAST_OTHER - 3200:
            raise ValueError("insufficient competitor tail")
        if kind == "overlap" and onset >= LAST_OTHER:
            # Never claim an overlap when a late, short target missed the interferer.
            shift = onset - LAST_OTHER + 640
            onset -= shift
            end -= shift
            last = end
            ends = (end,)
        # Fade either bed at the shared boundary, independent of the label.
        if context != "speech":
            after = np.zeros_like(bed) if context == "silence" else tape
            alpha = np.minimum(1.0, np.arange(N - last) / 80)
            bed[last:] += (after[last:] - bed[last:]) * alpha
        base = bed.copy()
        others = []
        if kind in ("interrupt", "fragment"):
            self.competitor(
                base,
                bed,
                snr,
                others,
                end=max(6400, min(LAST_OTHER, end - 960, onset + 1280)),
                fragment=kind == "fragment",
            )
        elif kind == "overlap":
            self.competitor(base, bed, snr, others, end=min(end - 320, LAST_OTHER))
        elif kind == "transient":
            t = max(0, onset - 3200)
            base[t : t + 3200] += r.normal(0, 0.06, 3200) * np.hanning(3200)
        if context == "speech":
            self.competitor(base, bed, snr, others, onset=last)
        full, cut = base.copy(), base.copy()
        meta = []
        regions = []
        # An intact natural tail is retained when no splice is requested.
        splice = context == "speech" or r.random() < 0.5
        for t, (_path, x, a, b, n) in zip(ends, targets, strict=True):
            offset = t - b
            noise = np.pad(
                bed[offset : offset + 16000], (0, max(0, offset + 16000 - N))
            )
            y, lo, hi, valid = component(x, noise, snr, 10 ** r.uniform(-0.3, 0.3))
            if (lo, hi) != (a, b) or (snr != "clean" and not valid):
                raise ValueError("unreliable local support")
            if valid and splice:
                # Compensate the intact splice envelope on the same local
                # support. Its paired prefix receives exactly the same gain.
                active = y[a:b].copy()
                active[-80:] *= np.linspace(1, 0, 80)
                y *= rms(y[a:b]) / rms(active)
            # Equal gain, phase and post-splice recording. Align the shorter
            # prefix to the same end as p14, never fabricate a shifted label.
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
            meta.append(
                {
                    "end": t,
                    "removed": n,
                    "remaining": b - a - n,
                    "onset": t - (b - a - n),
                }
            )
        scale = min(1.0, 0.98 / max(1e-12, *(abs(v).max() for v in (full, cut, base))))
        scale, measured = check_snr(regions, snr, scale)
        shared = {
            "scene": kind,
            "snr": snr,
            "context": context,
            "pair": self.index,
            "gain": scale,
            "targets": tuple(v[0] for v in targets),
            "competitors": tuple(others),
            "removed": encode(base, self.count, "removed", scale),
        }
        aux = (
            clear_window(onset, end, TARGET)
            if kind in ("single", "late") and not others
            else None
        )
        self.index += 1
        return (
            Stream(
                encode(full, self.count, "full", scale),
                ends=ends,
                measured=tuple(measured),
                auxiliary=aux,
                **shared,
            ),
            Stream(encode(cut, self.count, "cut", scale), cuts=tuple(meta), **shared),
        )

    def negative(self, i):
        if i >= 24:
            silence = i % 4 == 0
            bed = self.bed("clean" if silence else "ambient")[0]
            return Stream(
                encode(bed, self.count, "ambient"),
                "silence" if silence else "ambient",
                "none",
            )
        snr = self.condition()
        bed, _ = self.bed(snr)
        mix = bed.copy()
        others = []
        end = int(self.rng.integers(FIRST, LAST_OTHER + 1))
        self.competitor(mix, bed, snr, others, end=end)
        a, b, path = others[0]
        aux = clear_window(a, b, WORDS.index(path.split("/")[0]))
        if i % 2:
            # A short first word can start within 1,600 samples of LAST_OTHER.
            # Keep the same draw and shift only a late second word, never crop it.
            proposed = a + int(self.rng.integers(-2000, 1601))
            self.competitor(
                mix,
                bed,
                snr,
                others,
                end=min(LAST_OTHER, max(6400, proposed)),
            )
            aux = None
        return Stream(
            encode(mix, self.count, "speech"),
            "other",
            snr,
            competitors=tuple(others),
            auxiliary=aux,
        )

    def batch(self):
        pairs = [
            self.paired(KINDS[self.index % 7], CONTEXTS[self.index % 3])
            for _ in range(16)
        ]
        batch = [p[k] for k in (0, 1) for p in pairs] + [
            self.negative(i) for i in range(32)
        ]
        for s in batch:
            self.count["scene_" + s.scene] += 1
            self.count["snr_" + s.snr] += 1
            self.count["context_" + (s.context or "none")] += 1
            self.count["events"] += len(s.ends)
        return batch
