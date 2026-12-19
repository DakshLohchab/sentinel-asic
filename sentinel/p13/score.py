"""Continuous-only sweep. Closed loop confirmation uses the full decoder."""

import numpy as np
from sentinel.p12.stream import Decoder, match
from sentinel.p12.experiment import grid
import yaml
from pathlib import Path
from .data import CFG


def decode(z, policy, active=None, fast=False):
    d = Decoder(**policy)
    if fast:
        assert active is None
        # Outside these neighborhoods no trigger, vote or disarm can survive.
        threshold = policy.get("medium")
        ids = np.flatnonzero(
            np.asarray(z, dtype=float)
            >= (policy["high"] if threshold is None else threshold)
        )
        last = -1
        for i in ids.tolist():
            for j in range(max(last + 1, i), min(len(z), i + 21)):
                d.step(16384 + 2048 * j, z[j])
                last = j
        return d
    prev = 0
    for i, val in enumerate(z):
        t = 16384 + 2048 * i
        if active is not None:
            k = t // 256 - 1
            if not active[k] and t > d.until:
                d.sleep()
                prev = k + 1
                continue
            if not all(active[max(prev, d.until // 256) : k + 1]) and t > d.until:
                d.sleep()
            prev = k + 1
        d.step(t, val, active is None or active[k])
    return d


def sweep(streams, role):
    if role not in ["dev", "cal"]:
        raise ValueError("no tuning")
    old = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    old["refractory_ticks"] = [2]
    rows = []
    visited = set()

    def point(p):
        h = p["high"]
        key = h, p.get("medium"), p.get("low", -4)
        if key in visited:
            return
        visited.add(key)
        rates = []
        hits = []
        for name in CFG["profiles"] + CFG["conditions"][:3]:
            v = streams[name]
            wakes = decode(v["z"], p, fast=True).wakes
            if name in CFG["profiles"]:
                rates.append(len(wakes) / v["hours"])
            else:
                hits.append(len(match(v["ends"], wakes)) / len(v["ends"]))
        rows.append(
            dict(
                policy=p,
                hits=hits,
                rates=rates,
                rank=[
                    max(rates) <= 1,
                    min(hits),
                    sum(hits),
                    -max(rates),
                    p.get("medium") is None,
                ],
            )
        )

    for p in grid(old, False):
        point(p)

    def best(dual):
        return max(
            (
                r
                for r in rows
                if (r["policy"].get("medium") is not None) == dual
                and r["policy"]["high"] < 1e8
            ),
            key=lambda r: r["rank"],
        )["policy"]

    # Sweep around observed high negative scores as well as both grid leaders.
    edges = []
    for name in CFG["profiles"]:
        z = np.asarray(streams[name]["z"], dtype=float)
        top = np.sort(z)[-12:]
        edges.extend(top.tolist())
    for h in sorted(edges)[-12:]:
        point(dict(high=float(np.nextafter(h, np.inf))))
    for dual in [False, True]:
        p = best(dual)
        for delta in range(-20, 21):
            high = round(p["high"] + delta * 0.05, 6)
            if not dual or high > p["medium"]:
                point(dict(p, high=high))
            if dual:
                m = round(p["medium"] + delta * 0.05, 6)
                if p["low"] < m < p["high"]:
                    point(dict(p, medium=m))
    return max(rows, key=lambda row: row["rank"]), rows
