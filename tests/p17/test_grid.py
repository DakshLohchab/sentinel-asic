"""Cross-check every reviewed operating point using absolute release deadlines."""

import os

import numpy as np
import pytest
from numba import njit

from sentinel.p14.core import match14
from sentinel.p17.replay import NEG, PRIMARY, cuts, load


@njit
def independent(z, gate, h, lo, med, cutoff):
    out = []
    next_free = unlock = 0
    pending_until = -1
    for j in range(len(z)):
        if not gate[j] and j > pending_until:
            continue
        w = z[j, 0] if z[j, 1] >= cutoff else -1e9
        if w < lo:
            unlock = j
        if j < max(next_free, unlock):
            continue
        if w >= h or (w >= med and j <= pending_until):
            out.append(16384 + 2048 * j)
            next_free = j + 2
            unlock = j + 20
            pending_until = -1
        elif w >= med and gate[j]:
            pending_until = j + 2
    return out


@pytest.mark.skipif(not os.getenv("SENTINEL_SCORES"), reason="optional private replay")
def test_reviewed_policy_grid():
    z, m, grid = load(os.environ["SENTINEL_SCORES"])
    assert len(grid) == 1830
    groups = list(cuts(m))
    lookup = {p: j for j, p in enumerate(sorted({x[1] for x in groups}))}
    source = np.array([lookup[p] for _, p, _, _ in groups])
    which = np.array([k for _, _, k, _ in groups])
    valid = np.array([v for _, _, _, v in groups])
    ids = np.array([i for i, *_ in groups])
    probe = z["probe_z"][ids]
    cp = z["probe_live"][ids, 63::8]
    passes = 0
    for row in grid:
        p = row["policy"]
        args = (
            p["high"],
            p["low"],
            p.get("medium", np.inf),
            p.get("completion", -np.inf),
        )
        counts = []
        for mode in ("fixed", "continuous"):
            n = []
            for c in PRIMARY + NEG:
                live = (
                    z[c + "_live"][63::8]
                    if mode == "fixed"
                    else np.ones(len(z[c + "_z"]), bool)
                )
                wakes = independent(z[c + "_z"], live, *args)
                n.append(
                    len(match14(m[c]["ends"], wakes)) if c in PRIMARY else len(wakes)
                )
            assert n[:3] == [round(v * 103) for v in row[mode]["hits"]]
            assert n[3:] == row[mode]["rates"]
            hits = np.zeros((2, 103), bool)
            for i in range(len(probe)):
                if independent(
                    probe[i],
                    cp[i] if mode == "fixed" else np.ones(len(probe[i]), bool),
                    *args,
                ):
                    hits[which[i], source[i]] = True
            f = row[mode]["fragments"]
            assert list(hits.sum(1)) == [
                round(f[k] * 103) for k in ("aborted", "continued")
            ]
            assert list(hits[:, np.unique(source[valid])].sum(1)) == [
                round(f[k + "_nonempty"] * 102) for k in ("aborted", "continued")
            ]
            counts.append(n)
        passes += int(
            min(counts[0][:3] + counts[1][:3]) >= 98
            and max(counts[0][3:] + counts[1][3:]) <= 1
        )
    assert passes == 0
