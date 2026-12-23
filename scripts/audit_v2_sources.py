"""Audit Speech Commands metadata without scoring any model or changing labels."""

from collections import Counter
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sentinel.data import partition, pcm
from sentinel.p11.bench import bounds, reserve, tapered
from sentinel.download import digest


def audit(root):
    table = partition(root)
    table["role"] = reserve(table)
    evidence = {}
    seen = {}
    rng = np.random.default_rng(7319)
    for role, group in table.groupby("role"):
        if role == "unused":
            continue
        classes = {}
        for label, df in group.groupby("label"):
            durations = 0
            hashes = {}
            for name in df.path:
                with wave.open(str(root / name)) as f:
                    durations += f.getnframes()
                    sha = digest(root / name)
                    hashes[sha] = f.getnframes()
                    if seen.setdefault(sha, role) != role:
                        raise ValueError("cross-role duplicate")
            checks = []
            for name in rng.choice(df.path.to_numpy(), 5, replace=False):
                x = pcm(root / name, 16000)
                x = tapered(np.pad(x, (0, 16000 - len(x))))
                a, b = bounds(x)
                levels = abs(x.reshape(-1, 160)).mean(1)
                # Sensitivity to reducing the 12% peak criterion to 6%.
                idx = np.flatnonzero(levels > max(0.001, 0.06 * levels.max()))
                checks.append(
                    dict(
                        path=name,
                        onset=a,
                        end=b,
                        silent=not len(idx),
                        censored=a == 0 or b == 16000,
                        end_shift_ms=int((idx[-1] + 1) * 10 - b // 16)
                        if len(idx)
                        else None,
                    )
                )
            classes["other" if label else "go"] = dict(
                count=len(df),
                unique_files=len(hashes),
                unique_seconds=sum(hashes.values()) / 16000,
                seconds=durations / 16000,
                speakers=df.speaker.nunique(),
                words=dict(Counter(n.split("/")[0] for n in df.path)),
                audit=checks,
            )
        evidence[role] = classes
    return evidence


if __name__ == "__main__":
    print(json.dumps(audit(ROOT / "data/v2"), indent=2, sort_keys=True))
