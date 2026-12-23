"""Paired endpoint sampler. Source selection on host, rendering batched on device."""

from collections import Counter
import numpy as np
import torch
from sentinel.p11.bench import bounds
from .core import WORDS, TARGET

LENGTH = 57 * 256
GO = WORDS.index("go")


class Bank:
    def __init__(self, part, device="cpu", limit=None):
        paths = sorted(sum(part.words, []))
        if limit:
            paths = [
                p
                for w in WORDS
                for p in [v for v in paths if v.startswith(w + "/")][:limit]
            ]
        self.names = paths
        self.labels = np.array([WORDS.index(p.split("/")[0]) for p in paths])
        raw = np.zeros((len(paths), 16000), np.int16)
        spans = []
        for i, p in enumerate(paths):
            x = part.read(p, 16000)
            raw[i] = np.rint(x * 32768).astype(np.int16)
            spans.append(bounds(x))
        self.start, self.stop = np.array(spans).T
        self.raw = torch.from_numpy(raw)
        if device == "cuda":
            self.raw = self.raw.pin_memory().to(device, non_blocking=True)
        self.device = device
        self.beds = torch.from_numpy(
            np.stack(
                [
                    np.resize(x, len(max(part.noise.values(), key=len)))
                    for x in part.noise.values()
                ]
            )
        ).to(device)
        self.time = torch.arange(-LENGTH, 0, device=device)[None]
        self.index = np.arange(len(paths))
        self.target = self.index[self.labels == TARGET]
        self.other = self.index[self.labels != TARGET]
        # Matched cuts need a prefix plus >=100 ms of removed voiced tail.
        self.eligible = {
            w: self.index[(self.labels == w) & (self.stop - self.start >= 2400)]
            for w in [TARGET, GO]
        }
        assert all(len(i) > 0 for i in self.eligible.values())


class Draw:
    def __init__(self, seed=7319):
        self.rng = np.random.default_rng(seed)
        self.order = {}
        self.count = Counter()
        self.quality = None

    def take(self, key, group, n):
        q = self.order.setdefault(key, [])
        while len(q) < n:
            q.extend(self.rng.permutation(group).tolist())
        a = np.asarray(q[:n])
        del q[:n]
        return a

    def batch(self, b):
        # 218 full/bed rows with 38 matched prefix copies appended.
        r = self.rng
        pos = np.r_[
            self.take("positive_pairs", b.eligible[TARGET], 24),
            self.take("positive", b.target, 22),
        ]
        neg = np.r_[
            self.take("go_pairs", b.eligible[GO], 14), self.take("broad", b.other, 132)
        ]
        base = np.r_[pos, neg, np.zeros(26, dtype=int)]
        pair = np.r_[0:24, 46:60]
        idx = np.r_[np.arange(218), pair]
        paths = base[idx]
        prefix = np.arange(256) >= 218
        ambient = (np.arange(256) >= 192) & ~prefix
        end = b.stop[paths].copy()
        cut = r.integers(
            1600, np.minimum(4000, end[-38:] - b.start[paths[-38:]] - 640) + 1
        )
        end[-38:] -= cut
        age = r.integers(0, 4097, 218)[idx]
        # Never crop more than 10% of a full support where a positive age is possible.
        maxage = np.maximum(
            0, LENGTH - np.ceil(0.9 * (b.stop[base] - b.start[base])).astype(int)
        )
        age = np.minimum(age, maxage[idx])
        y = b.labels[paths].copy()
        # Only defer a tiny ambiguous cut, never assign a prefix a positive label.
        y[ambient | prefix] = 35
        context = r.integers(0, 3, 218)[idx]
        scene = r.permutation(np.arange(218) % 5)[idx]
        other = r.choice(b.other, 218)[idx]
        offset = r.integers(0, b.beds.shape[1] - LENGTH, 218)[idx]
        tape = r.integers(0, len(b.beds), 218)[idx]
        amp = r.uniform(-0.4, 0.25, 218)[idx]
        volume = r.uniform(-0.3, 0.3, 218)[idx]

        def vec(a):
            return torch.as_tensor(a, device=b.device)[:, None]

        t = b.time + vec(age)
        loc = t + vec(end)

        def read(ids, at):
            return (
                b.raw[vec(ids), at.clamp(0, 15999)].float()
                * (1 / 32768)
                * ((at >= 0) & (at < 16000))
            )

        fg = read(paths, loc) * (t < 0) * vec(~ambient)
        fg *= ((-t - 1) / 80).clamp(0, 1) * (loc / 80).clamp(0, 1)
        support = (loc >= vec(b.start[paths])) & (t < 0)
        bg = b.beds[vec(tape), vec(offset) + b.time + LENGTH]
        bg = (
            bg
            * (0.012 / bg.square().mean(1, True).clamp_min(1e-12).sqrt())
            * vec(10.0**volume).float()
        )
        # Copy the full arm's level multiplier to its cut mate to avoid class cues.
        scale = (
            (bg.square() * support).sum(1, True)
            / (fg.square() * support).sum(1, True).clamp_min(1e-10)
        ).sqrt()
        scale *= vec(10.0 ** ((25 - 5 * scene) / 20)).float()
        scale = torch.where(vec(scene == 0), vec(10.0**amp).float(), scale)
        scale = scale[torch.as_tensor(idx, device=b.device)]
        fg = fg * scale
        bg = bg * vec(scene != 0)
        tail = (t / 80).clamp(0, 1)
        bg = bg * torch.where(vec((context == 0) & ~ambient), 1 - tail, 1.0)
        talk = (
            read(other, t + vec(b.start[other]))
            * tail
            * vec((context == 2) & ~ambient)
            * 0.45
        )
        mix = fg + bg + talk
        peak = mix.abs().amax(1, True)
        common = peak[:218].clone()
        pairidx = torch.as_tensor(pair, device=b.device)
        common[pairidx] = torch.maximum(common[pairidx], peak[-38:])
        gain = (0.98 / common.clamp_min(1e-12)).clamp_max(1)[
            torch.as_tensor(idx, device=b.device)
        ]
        out = mix * gain
        counts = torch.stack(
            [
                (peak > 1).sum(),
                (mix.abs() > 1).sum(),
                (out.abs() > 1).sum(),
                (gain < 1).sum(),
            ]
        )
        self.quality = counts if self.quality is None else self.quality + counts
        self.count.update(
            {
                "batches": 1,
                "complete_marvin": 46,
                "prefix": 38,
                "ambient": 26,
                "broad": 146,
            }
        )
        self.count.update("label_" + str(v) for v in y.tolist())
        self.count.update(
            "source_" + str(v) for v in b.labels[paths[~ambient]].tolist()
        )
        self.count.update("snr_" + str(v) for v in scene.tolist())
        out = (out.clamp(-1, 1) * 32768).round().clamp(-32768, 32767) / 32768
        return out, torch.as_tensor(y, device=b.device)
