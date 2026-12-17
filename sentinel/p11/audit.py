"""Independent reconstruction from archived event clocks, without model inference."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def run(dest: Path, root: Path = Path("results/metrics")) -> dict:
    dest.mkdir(exist_ok=True, parents=True)
    cfg = json.loads((root/"config.json").read_text())
    policies = json.loads((root/"tuned.json").read_text())["policies"]
    a, d, ev = cfg["audio"], cfg["detector"], cfg["evaluation"]
    low, high = np.rint(np.array(ev["match_seconds"])*a["rate"]).astype(int)
    cooldown = a["frame"]*d["cooldown"]
    delay = a["frame"]*a["frames"]-a["history"]
    slot = a["frame"]*ev["slot_frames"]
    rows, counts = [], []
    table = pd.read_csv(root/"streams.csv")
    for cond, group in table.groupby("condition"):
        events = pd.read_csv(root/f"events_{cond}.csv.gz")
        labels = pd.read_csv(root/f"annotations_{cond}.csv.gz")
        def times(tag):
            return events.loc[events.name == tag,"sample"].to_numpy()
        edges, starts, wakes = times("trigger"), times("capture"), times("D_BALANCED")
        finish = len(labels)*slot
        ends = starts+delay
        ends = ends[ends <= finish]
        assert np.isin(wakes, ends).all()
        archived = group.set_index("name").loc["D_BALANCED"]
        assert len(ends) == archived.candidates
        hits = 0
        for t in labels.loc[labels.label == 0,"onset"]:
            def inside(x):
                return x[(x >= t+low) & (x <= t+high)]
            available = inside(ends)
            hit = inside(wakes)
            hits += bool(len(hit))
            if len(hit):
                category = "hit"
            elif not len(inside(edges+delay)):
                category = "no_timed_edge"
            elif not len(available):
                category = "busy"
            elif all(np.any((wakes < end) & (wakes+cooldown > end)) for end in available):
                category = "cooldown"
            else:
                category = "no_wake"
            rows.append(dict(condition=cond, insertion=t, opportunities=len(available), outcome=category,
                             C=int(bool(len(inside(times("C_BALANCED"))))), D=int(bool(len(hit))),
                             pre_insertion=int(len(hit)>0 and hit[0]-delay<t)))
        assert (hits,len(wakes)-hits) == (archived.tp,archived.fp)
        counts.append(dict(condition=cond,hits=hits,wakes=len(wakes),hours=finish/a["rate"]/3600,
                           triggers=len(edges),boundary32=int((edges%slot==2*a["frame"]).sum()),
                           candidates=len(ends),full=int(archived.exit_16),refreshes=int(archived.refreshes)))
    detail = pd.DataFrame(rows)
    summary = pd.DataFrame(counts)
    speech = summary[summary.condition!="negative"]
    detail.to_csv(dest/"opportunities.csv",index=False)
    summary.to_csv(dest/"timelines.csv",index=False)
    results = dict(outcomes=detail.outcome.value_counts().to_dict(),
                   opportunities=int((detail.opportunities>0).sum()),
                   thresholds_equal=policies["C_BALANCED"] == policies["D_BALANCED"],
                   paired=pd.crosstab(detail.C, detail.D).to_numpy().tolist(),
                   pre_insertion=int(detail.pre_insertion.sum()),
                   speech=speech.sum(numeric_only=True).to_dict(),
                   negative=summary[summary.condition=="negative"].iloc[0].to_dict())
    (dest/"audit.json").write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))
    return results
