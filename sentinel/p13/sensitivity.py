"""Read-only development diagnostics. Never change the registered choice."""

from collections import Counter
import gzip, json
from pathlib import Path
import numpy as np
import yaml
from sentinel.p12.experiment import grid
from .score import decode, match
from .data import CFG, OUT, save


def run():
    old = yaml.safe_load(Path("configs/phase1_2.yaml").read_text())
    report = {}
    for word in CFG["words"]:
        original = {}
        for name in ("reference", "corrected"):
            p = OUT / (name + "_" + word)
            evidence = json.loads((p / "events.json").read_text())
            loaded = {}
            detail = {}
            for c, arms in evidence.items():
                raw = json.loads(gzip.decompress((p / (c + ".json.gz")).read_bytes()))
                rows = raw["placements"]
                labels = [e for e in rows if e["target"]]
                ends = [e["end"] for e in labels]
                loaded[c] = (np.asarray(raw["scores"]), ends)
                hits = set(arms["continuous"]["ids"])
                if name == "reference":
                    original[c] = (rows, hits)
                assert [(e["path"], e["onset"], e["end"]) for e in rows] == [
                    (e["path"], e["onset"], e["end"]) for e in original[c][0]
                ]
                errors = [
                    abs(e["post_error"]) for e in rows if e["post_error"] is not None
                ]
                detail[c] = dict(
                    scenes=Counter(e["scene"] for e in labels),
                    matched=Counter(
                        e["scene"] for i, e in enumerate(labels) if i in hits
                    ),
                    censored=sum(e["censored"] for e in labels),
                    valid=len(errors),
                    post_max=max(errors, default=None),
                    post_outside=sum(e > 0.25 for e in errors),
                    zero=sum(e["zero"] for e in rows),
                    overlap_sir=sum(e["sir"] is not None for e in rows),
                    lost_vs_reference=sorted(original[c][1] - hits),
                    gained_vs_reference=sorted(hits - original[c][1]),
                )
            rows = []
            for policy in grid(old, True):
                totals = []
                for c in CFG["profiles"] + CFG["conditions"][:3]:
                    z, ends = loaded[c]
                    wakes = decode(z, policy, fast=True).wakes
                    totals.append(len(match(ends, wakes)) if ends else len(wakes))
                rows.append(
                    dict(policy=policy, negative=totals[:5], primary=totals[5:])
                )
            report[p.name] = dict(detail=detail, old_grid=rows)
            print(p.name, len(rows), flush=True)
    save(OUT / "sensitivity.json", report)
