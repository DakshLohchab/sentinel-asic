"""M4. Enumerate validation score cutoffs, replaying the same event clock."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from numba import njit
from .bench import Benchmark, FRAME, FS
from .capture import run_stream
from .mining import load_finalists
from .scoring import apply, event_rows


@njit(cache=True)
def sweep(end,score,thresholds,starts,lo,hi,cool,confirm):
    """Return hits and unmatched wakes at every cutoff, including tied scores."""
    counts=np.zeros((len(thresholds),2),np.int64)
    for row,t in enumerate(thresholds):
        last=prev=-10**12
        index=0
        for i in range(len(end)):
            if score[i]<t:
                continue
            stamp=end[i]
            accept=confirm==0 or stamp-prev<=confirm
            prev=stamp
            if not accept or stamp-last<cool:
                continue
            last=stamp
            while index<len(starts) and starts[index]+hi<stamp:
                index+=1
            if index<len(starts) and stamp>=starts[index]+lo:
                counts[row,0]+=1
                index+=1
            else:
                counts[row,1]+=1
    return counts


def curves(timelines: list,cfg: dict) -> pd.DataFrame:
    if not timelines or any(t.role!="cal" for t in timelines):
        raise ValueError("Calibration accepts only reserved calibration timelines")
    n=sum(len(t.truth) for t in timelines)
    hours=sum(t.hours for t in timelines if t.condition=="negative")
    if n==0 or hours<=0:
        raise ValueError("Need both keywords and dedicated negatives")
    limits=[round(v*FS) for v in cfg["matching"]]
    results=[]
    for rule,margin,confirmation,cooldown in [
        ("odds",.75,False,True),("probability",0.,False,True),
        ("odds",.75,True,True),("odds",.75,False,False)]:
        scores=[]
        for tl in timelines:
            p,odds,gap=tl.evidence()
            scores.append(p if rule=="probability" else np.where(gap>=margin,odds,-np.inf))
        grid=np.unique(np.concatenate(scores+[np.array([.41,0.,1.1]) if rule=="probability"
                                             else np.array([-100.,100.])]))
        grid=grid[np.isfinite(grid)]
        counts=np.zeros((len(grid),3),int)
        for tl,values in zip(timelines,scores):
            pair=sweep(tl.slots[:,1],values,grid,np.array([w.start for w in tl.truth],dtype=np.int64),
                       *limits,cfg["cooldown_frames"]*FRAME if cooldown else 0,
                       cfg["confirm_frames"]*FRAME if confirmation else 0)
            if tl.condition=="negative":
                counts[:,2]+=pair[:,1]
            else:
                counts[:,:2]+=pair
        results.append(pd.DataFrame(dict(rule=rule,margin=margin,confirmation=confirmation,cooldown=cooldown,
                 threshold=grid,hits=counts[:,0],recall=counts[:,0]/n,false=counts[:,1],
                 negative=counts[:,2],negative_h=counts[:,2]/hours)))
    return pd.concat(results,ignore_index=True)


def policy(row) -> dict:
    return dict(rule=row.rule,margin=float(row.margin),confirmation=bool(row.confirmation),
                cooldown=bool(row.cooldown),threshold=float(row.threshold))


def select(table,cfg):
    eligible=table[table.cooldown & (table.negative_h<=cfg["false_limit"])]
    if eligible.empty:
        raise ValueError("No feasible calibration point, including reject-all")
    return eligible.sort_values(["hits","negative","false","threshold"],
                                 ascending=[False,True,True,False],kind="stable").iloc[0]


def run(parts: dict,cfg: dict,out: Path):
    dest=out/"m4"
    dest.mkdir(exist_ok=True)
    spec=json.loads((out/"m3/gate.json").read_text())
    models=load_finalists(out)
    groups={s:[] for s in models}
    monitoring=[]
    start=perf_counter()
    for condition in [*cfg["snrs"],"negative"]:
        bench=Benchmark(parts["cal"],cfg,"cal",str(condition))
        lines,stats=run_stream(bench,cfg,models,spec)
        monitoring.append(stats)
        for s,line in lines.items():
            groups[s].append(line)
        print(f"Calibration {condition}, {len(line.slots)} windows, elapsed {perf_counter()-start:.1f}s",flush=True)
    pd.DataFrame(monitoring).to_csv(dest/"monitoring.csv",index=False)
    operating,comparisons={},[]
    for s,lines in groups.items():
        table=curves(lines,cfg)
        table.to_csv(dest/f"curve_{s}.csv.gz",index=False)
        best=select(table,cfg)
        operating[s]=policy(best)
        for tag,subset in table.groupby(["rule","confirmation","cooldown"]):
            feasible=subset[subset.negative_h<=cfg["false_limit"]]
            chosen=feasible.sort_values(["hits","negative","false"],ascending=[False,True,True]).iloc[0]
            comparisons.append(dict(seed=s,point="constrained",**chosen.to_dict()))
        original=table[(table.rule=="probability")&(table.threshold==.41)].iloc[0]
        maximal=table[table.cooldown].sort_values(["hits","negative","false"],ascending=[False,True,True]).iloc[0]
        comparisons.extend([dict(seed=s,point=label,**r.to_dict()) for label,r in
                            [("original_threshold",original),("max_recall",maximal),("frozen",best)]])
        for line in lines:
            ids,_=apply(line,operating[s],cfg)
            if line.condition=="negative":
                assert len(ids)==best.negative
        print(f"Seed {s}, frozen {operating[s]}, recall {best.recall:.4f}, negative/h {best.negative_h}",flush=True)
    pd.DataFrame(comparisons).to_csv(dest/"comparisons.csv",index=False)
    (dest/"operating.json").write_text(json.dumps(operating,indent=2))
