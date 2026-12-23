"""Label-balanced timing across words, without replacement across broad speech."""

import numpy as np
import torch
from collections import Counter
from .data import VOCAB, component, encode, bounds, tapered


class Sampler:
    def __init__(self, part, seed):
        self.rng = np.random.default_rng(seed)
        self.paths = sum(part.words, [])
        self.order = []
        self.counts = Counter()
        self.levels = Counter()
        self.by_word = Counter()
        self.seen = set()

    def batch(self, part, n=64):
        r = self.rng
        audio = []
        labels = []
        for i in range(n):
            bed = part.sample_noise(r, 16384)[2].astype(float)
            bed *= 10 ** r.uniform(-1, 0.2)
            if i % 8 == 0:
                if r.random() < 0.2:
                    bed.fill(0)
                kind = "background"
                y = 35
            else:
                partial = i % 8 == 1
                if partial:
                    path = self.paths[r.integers(len(self.paths))]
                else:
                    if not self.order:
                        self.order = r.permutation(len(self.paths)).tolist()
                    path = self.paths[self.order.pop()]
                    self.seen.add(path)
                word = path.split("/")[0]
                x = tapered(part.read(path, 16000))
                a, b = bounds(x)
                age = (
                    -int(r.integers(1, max(2, int(0.75 * (b - a)))))
                    if partial
                    else int(r.integers(4097))
                )
                start = 16384 - age - b
                coverage = (min(16384, start + b) - max(0, start + a)) / max(1, b - a)
                y = -100 if partial or coverage < 0.9 else VOCAB.index(word)
                kind = "partial" if partial else "speech"
                self.by_word[word] += 1
                if coverage < 0.9 and not partial:
                    self.counts["short_" + word] += 1
                if r.random() < 0.25:
                    bed.fill(0)
                lo = max(0, -start)
                hi = min(16000, 16384 - start)
                clip = x[lo:hi]
                region = slice(start + lo, start + hi)
                level = 10 ** r.uniform(-0.4, 0.25)
                snr = r.choice([20, 10, 0, -5]) if r.random() < 0.65 else "clean"
                w, _, _, _ = component(clip, bed[region], snr, level)
                bed[region] += w
                if r.random() < 0.22:
                    other = part.read(self.paths[r.integers(len(self.paths))], 16000)
                    l, u = bounds(other)
                    stop = min(16384, start + a + int(r.integers(-2500, 3200)))
                    size = min(u - l, stop)
                    if size > 0:
                        bed[stop - size : stop] += other[
                            u - size : u
                        ] * 10 ** r.uniform(-0.6, 0)
                        self.counts["context"] += 1
                        if stop > start + a:
                            y = -100
                            self.counts["overlap"] += 1
            self.counts[kind] += 1
            self.counts["ignored"] += int(y < 0)
            audio.append(encode(bed, self.levels, kind))
            labels.append(y)
        return torch.from_numpy(np.stack(audio)), torch.tensor(labels)
