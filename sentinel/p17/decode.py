"""Score observations occur at absolute 128 ms ticks, starting at sample 16384."""

from math import inf

FIRST, STEP = 16384, 2048


def historical(scores, active, policy, raw=False):
    """1.6 replay only. The veto used to manufacture a release observation."""
    vote = last = -100
    armed = True
    out = []
    for i, (word, completion) in enumerate(scores):
        natural = active is None or active[i]
        if not natural and i > vote + 2:
            continue
        eligible = completion >= policy.get("completion", -inf)
        if (word if eligible or raw else -1e9) < policy["low"]:
            armed = True
        if not eligible or i - last < 2 or (not armed and i - last < 20):
            continue
        medium = word >= policy.get("medium", inf)
        if word >= policy["high"] or (medium and i <= vote + 2):
            out.append(FIRST + STEP * i)
            last, armed, vote = i, False, -100
        elif medium and natural:
            vote = i
    return out


class Decoder:
    """One cutoff, with absolute tick indices so sleep cannot invent evidence."""

    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.armed = True
        self.previous = -1
        self.wakes = []

    def observe(self, index, score):
        from math import isfinite

        if index <= self.previous or (score is not None and not isfinite(score)):
            raise ValueError("invalid observation")
        self.previous = index
        if score is None:
            return False
        elapsed = index - self.wakes[-1] if self.wakes else inf
        if score < self.cutoff or elapsed >= 20:
            self.armed = True
        if self.armed and elapsed >= 2 and score >= self.cutoff:
            self.wakes.append(index)
            self.armed = False
            return True
        return False


def matches(ends, wakes):
    """Retain absolute sample times of every unmatched interrupt."""
    from sentinel.p14.core import match14

    ids = match14(ends, wakes)
    strict = match14(ends, wakes, 0)
    used = set(ids.values())
    extras = [t for j, t in enumerate(wakes) if j not in used]
    duplicates = [t for t in extras if any(e - STEP <= t <= e + 8192 for e in ends)]
    premature = [
        t
        for t in extras
        if t not in duplicates and any(e - 8192 <= t < e - STEP for e in ends)
    ]
    return {
        "ids": ids,
        "hits": len(ids),
        "strict_hits": len(strict),
        "strict_ids": strict,
        "extras": extras,
        "duplicates": duplicates,
        "premature": premature,
        "delays": [wakes[j] - ends[i] for i, j in ids.items()],
    }
