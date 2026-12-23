"""Independent FP32 score certificate. No pickle or network evaluation."""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .decode import FIRST, STEP, historical

PRIMARY = ("clean", "20", "10")
NEG = ("silence", "W0", "W1", "W2", "W3")


def load(path):
    if (
        hashlib.sha256(Path(path).read_bytes()).hexdigest()
        != "f7de9875e999ef6fab6dc8ccc147fe9017bdcfab97e1e2369d990f22a9c8335d"
    ):
        raise ValueError("unexpected archive")
    with zipfile.ZipFile(path) as archive:
        src = json.loads(archive.read("review.json"))["source"]
        digest = hashlib.sha256(archive.read("best_p16_wide.pt")).hexdigest()
        if (
            src["epoch"] != 35
            or src["sha256"] != digest
            or digest
            != "d595be36ad7b46305d3b147fdb97f8a3c5205ffe2427bc9b9b451b1ef4905d82"
        ):
            raise ValueError("checkpoint mismatch")
        with np.load(
            io.BytesIO(archive.read("dev_scores.npz")), allow_pickle=False
        ) as data:
            return (
                dict(data),
                json.loads(archive.read("dev_metadata.json")),
                json.loads(archive.read("policies.json")),
            )


def cuts(meta):
    for i, row in enumerate(meta["probe_rows"]):
        if row["kind"] == "cut" and row["context"] != "legacy":
            yield (
                i,
                row["path"],
                int(row["context"] == "speech"),
                row["meta"]["remaining"] > 0,
            )


def cohorts(zs, meta, p, gated):
    hits = [set(), set()]
    nonempty = set()
    for i, path, k, valid in cuts(meta):
        if valid:
            nonempty.add(path)
        mask = zs["probe_live"][i, 63::8] if gated else None
        if historical(zs["probe_z"][i], mask, p):
            hits[k].add(path)
    return [len(s) for s in hits], [len(s & nonempty) for s in hits], len(nonempty)


def evidence(z, pair):
    """Values at final tick. For pairs, keep BOTH candidates separately."""
    if not pair:
        return z[None]
    x = np.pad(z.astype(float), ((2, 0), (0, 0)), constant_values=-np.inf)
    return np.minimum(z, np.stack([x[:-2], x[1:-1]]))


def frontier(points, thresholds):
    """Visit strongest completion first. Query prefix-best word at each cutoff."""
    w, q = points.reshape(-1, 2).T
    order = np.argsort(-q)
    n = np.searchsorted(-q[order], -thresholds, side="right")
    return np.r_[-np.inf, np.maximum.accumulate(w[order])][n]


def ceiling(positive, negative):
    # Only positive completion breakpoints matter. Raising to the next one
    # preserves all possible positive evidence and can only relax the floor.
    events = []
    sizes = []
    for z, ends in positive:
        t = FIRST + STEP * np.arange(len(z))
        single, pair = evidence(z, False), evidence(z, True)
        sizes.append(len(ends))
        for end in ends:
            k = (t >= end - STEP) & (t <= end + 8192)
            events.append((single[:, k], pair[:, k]))
    thresholds = np.unique(
        np.r_[-np.inf, np.concatenate([a[..., 1].ravel() for e in events for a in e])]
    )
    possible = np.zeros((len(events), len(thresholds)), bool)
    for kind in (0, 1):
        floor = np.full_like(thresholds, -np.inf)
        for group in negative:
            # Independent trial resets, or contiguous 221-tick slices
            # separated by 19 unused ticks. No cross-boundary pair.
            peaks = {}
            for key, z in group:
                score = frontier(evidence(z, kind), thresholds)
                peaks[key] = np.maximum(peaks.get(key, -np.inf), score)
            if len(peaks) >= 2:
                runner = np.sort(np.stack(list(peaks.values())), axis=0)[-2]
                floor = np.maximum(floor, runner)
        for i, event in enumerate(events):
            possible[i] |= frontier(event[kind], thresholds) > floor
    return [int(m.sum(0).max()) for m in np.split(possible, np.cumsum(sizes)[:-1])]


def bounds(zs, meta):
    positives = [(zs[c + "_z"], meta[c]["ends"]) for c in PRIMARY]
    groups = [[], []]
    for i, path, k, _ in cuts(meta):
        groups[k].append((path, zs["probe_z"][i]))
    blocks = []
    for c in NEG:
        z = zs[c + "_z"]
        if meta[c]["hours"] != 1:
            raise ValueError("hourly bound needs one hour per profile")
        for start in (0, -120):
            blocks.append(
                [(i, z[max(0, i) : i + 221]) for i in range(start, len(z), 240)]
            )
    return ceiling(positives, groups), ceiling(positives, blocks)
