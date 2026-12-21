"""Paths, immutable roles and time windows. Run from the repository root."""

from pathlib import Path
import json, hashlib, yaml
from sentinel.download import digest
from sentinel.p11.bench import corpus
from sentinel.p12.stream import match
from sentinel.p13.data import save, VOCAB

CFG = yaml.safe_load(Path("configs/phase1_4.yaml").read_text())
OLD = Path("results/phase1_3")
OUT = Path("results/phase1_4")
WORK = Path("data/p14")
WORDS = json.loads((OLD / "profile.json").read_text())["words"]
TARGET = WORDS.index("marvin")


def parts():
    WORK.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    result = corpus(WORK)
    assert digest(WORK / "partitions.json") == CFG["splits"]
    assert WORDS == VOCAB and len(WORDS) == 35
    return result


def match14(ends, wakes, early=2048):
    """Same cardinality and tie rule as p12, widening only the lower edge."""
    if early == 0:
        return match(ends, wakes)
    from bisect import bisect_left, bisect_right

    # Disjoint sets are common. Sparse dynamic programming for close pairs.
    states = {-1: (0, 0, ())}
    for i, end in sorted(enumerate(ends), key=lambda r: r[1]):
        before = states.copy()
        for j in range(
            bisect_left(wakes, end - early), bisect_right(wakes, end + 8192)
        ):
            count, delay, pairs = min((v for k, v in before.items() if k < j))
            cand = (count - 1, delay + wakes[j] - end + early, pairs + ((i, j),))
            if j not in states or cand < states[j]:
                states[j] = cand
    return dict(min(states.values())[2])
