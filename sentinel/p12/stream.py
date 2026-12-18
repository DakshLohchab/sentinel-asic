"""Only samples and past decisions enter the runtime."""

from collections import Counter
from bisect import bisect_left, bisect_right
import numpy as np
import torch
from .network import Cache

TICK = 2048


def match(ends, wakes, shift=0):
    """Sparse maximum-cardinality monotone matching, then minimum latency.

    Equal windows allow uncrossing without changing total delay. Records in
    the prefix tree reference immutable predecessors. Ties prefer earlier
    last wake then earlier end and insertion id, recursively.
    """
    tree = [0] * (len(wakes) + 1)
    nodes = [((0, 0, 0, 0, 0), None, None, None)]

    def best(a, b):
        return a if nodes[a][0] >= nodes[b][0] else b

    def query(j):
        result = 0
        while j:
            result = best(result, tree[j])
            j -= j & -j
        return result

    for i in sorted(range(len(ends)), key=lambda k: ends[k]):
        e = int(ends[i]) + shift
        for j in reversed(range(bisect_left(wakes, e), bisect_right(wakes, e + 8192))):
            p = query(j)
            n, c, *_ = nodes[p][0]
            nodes.append(((n + 1, c - (wakes[j] - e), -j, -e, -i), i, j, p))
            k = j + 1
            while k < len(tree):
                tree[k] = best(tree[k], len(nodes) - 1)
                k += k & -k
    result = {}
    p = query(len(wakes))
    while p:
        _, i, j, p = nodes[p]
        result[i] = j
    return result


class Decoder:
    def __init__(self, high, medium=None, low=-4, refractory=2):
        if medium is not None and not low < medium < high:
            raise ValueError("threshold order")
        self.high, self.medium, self.low = high, medium, low
        self.ref = refractory * TICK
        self.last = self.previous = None
        self.released = True
        self.stats = Counter()
        self.wakes = []
        self.suppressed = set()
        self.sleep()

    def sleep(self):
        self.vote = self.previous = None
        self.until = -1

    def step(self, t, z, natural=True):
        if self.previous is not None:
            if t <= self.previous:
                raise ValueError("duplicate time")
            if t != self.previous + TICK:
                self.stats["missing"] += (t - self.previous) // TICK - 1
                self.sleep()
        self.previous = t
        if not natural:
            self.stats["forced"] += 1
        if z < self.low:
            self.released = True
        if self.last is not None:
            age = t - self.last
            if age < self.ref or (not self.released and age < 20 * TICK):
                self.stats["disarmed"] += 1
                if z >= self.high or (self.medium is not None and z >= self.medium):
                    self.stats["suppressed"] += 1
                    self.suppressed.add(t)
                return False
            if not self.released:
                self.stats["timeout"] += 1
            self.last = None
        if self.vote is not None and t - self.vote > 2 * TICK:
            self.vote = None
        medium = self.medium is not None and z >= self.medium
        if z >= self.high or (medium and self.vote is not None):
            self.wakes.append(t)
            self.last = t
            self.released = False
            self.vote = None
            self.until = -1
            return True
        if medium and natural:
            self.vote = t
            self.until = t + 2 * TICK
        return False


def score(logits):
    return logits[..., 0] - torch.logsumexp(logits[..., 1:], -1)


def blocks(chunks):
    tail = np.empty(0, dtype="f")
    for x in chunks:
        x = np.concatenate([tail, x])
        k = len(x) // 256 * 256
        yield from x[:k].reshape(-1, 256)
        tail = x[k:].copy()


def listen(chunks, front, model, decoder, gate=(80, 32), kind="selective"):
    """Cheap level gate, then exact cold history followed by eight new spectra."""
    ring = np.empty((64, 256), dtype="f")
    cache = None
    stats = Counter()
    log = []
    floor = 0.0
    noise_run = []
    high = 0
    active = 0
    was = False
    episode = 0
    age = 0
    period = TICK // front.hop
    with torch.inference_mode():
        for k, x in enumerate(blocks(chunks), 1):
            t = k * 256
            ring[(k - 1) % 64] = x
            stats["pcm_writes"] += 256
            level = float(np.abs(x).mean())
            # Only a sustained broadband, stationary run can raise the floor
            # while held. Neither the watchdog nor episode age forces sleep.
            if level > 0.0012 and np.abs(np.diff(x)).mean() > 1.15 * level:
                noise_run.append(level)
                if len(noise_run) == 16:
                    if max(noise_run) < 1.45 * min(noise_run):
                        floor = max(floor, min(noise_run))
                        stats["floor_updates"] += 1
                    noise_run.clear()
            else:
                noise_run.clear()
            loud = level > 1.55 * floor + 0.0012
            if not loud:
                floor += 0.035 * (level - floor)
            high = high + 1 if loud else 0
            if gate and high == 2:
                stats["edges"] += 1
                active = max(active, k + gate[0])
            if gate and high >= 2:
                active = max(active, k + gate[1])
            natural = gate is None or k <= active
            if not natural and t > decoder.until:
                if was:
                    decoder.sleep()
                    cache = None
                    age = 0
                was = False
                stats["idle"] += 1
                continue
            was = True
            age += 1
            stats["active"] += 1
            stats["watchdog"] += int(age % 625 == 0)
            if k < 64 or k % 8:
                continue
            cold = cache is None
            if cold:
                episode += 1
                cache = Cache(model, kind, period)
            count = 64 if cold else (TICK + front.n - front.hop) // 256
            raw = ring[np.arange(k - count, k) % 64].reshape(-1)
            stats["pcm_reads"] += len(raw)
            features = front(torch.from_numpy(raw))[None, None]
            frame = (t - front.n) // front.hop
            stats["fft"] += features.size(2)
            before = cache.mac
            logits, _ = cache.update(features, frame)
            stats["mac"] += cache.mac - before
            z = score(logits).item()
            wake = decoder.step(t, z, natural)
            log.append((t, episode, cold, frame - features.size(2) + 1, frame, z, wake))
    stats["pending_eof"] = int(decoder.until > stats["pcm_writes"])
    return log, stats + decoder.stats


def rollout(scores, policy):
    """Continuous-only replay. Gated candidates must call listen separately."""
    d = Decoder(**policy)
    for t, z in scores:
        d.step(t, z)
    return d
