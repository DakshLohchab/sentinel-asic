"""Post-lock summaries. Never used for training, selection or calibration."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .bench import SIZE


def pooled(table: pd.DataFrame,latencies: pd.DataFrame) -> pd.DataFrame:
    positive=table[(~table.removed)&(table.condition!="negative")]
    removed=table[table.removed].groupby("policy")
    negatives=table[table.condition=="negative"].set_index("policy")
    keys="""hits misses false hours keywords pre_insertion suppressed possible one_to_one
    triggers false_triggers dropped chunk32 insertion32 rearm_timeouts retry candidates bins
    refresh idle valid unwanted incomplete candidate_steps scan_steps scans fallback steps rank_calls
    calls macs eligibility_reads history_reads candidate_reads feature_frames reused fft mel_macs
    classifier_macs feature_reads feature_writes prefix_calls prefix_macs lost gained
    exit128 exit256 exit512 ring_reads ring_writes""".split()
    g=positive.groupby("policy")
    s=g[keys].sum(min_count=1)
    s["recall"]=s.hits/s.keywords
    s["precision"]=s.hits/(s.hits+s.false)
    s["f1"]=2*s.hits/(2*s.hits+s.misses+s.false)
    s["opportunity"]=s.possible/s.keywords
    s["unique_opportunity"]=s.one_to_one/s.keywords
    s["false_h"]=s.false/s.hours
    s["active_fraction"]=g.apply(lambda d:np.average(d.active_fraction,weights=d.hours),include_groups=False)
    s["coverage"]=g.apply(lambda d:np.average(d.coverage,weights=d.keywords),include_groups=False)
    s["mean_bins"]=s.bins/s.candidates
    s["rate"]=s.steps/(3600*s.hours)
    s["removed_hits"]=removed.paired_wakes.sum()
    for k in ["false","hours","false_h","false_lo","false_hi","fft","steps","idle","unwanted",
              "calls","triggers","captures","retry","dropped","suppressed"]:
        s["negative_"+k]=negatives[k]
    s["monitored_precision"]=s.hits/(s.hits+s.false+s.negative_false)
    s["monitored_f1"]=2*s.hits/(2*s.hits+s.misses+s.false+s.negative_false)
    counters=["calls","bins","candidates","refresh","scans","fallback","scan_steps",
                 "candidate_steps","candidate_reads","eligibility_reads","history_reads",
                 "prefix_calls","exit128","exit256","exit512","fft","steps","classifier_macs","prefix_macs","macs","mel_macs","rank_calls","ring_reads",
                 "ring_writes","feature_reads","feature_writes","idle","valid","unwanted","incomplete"]
    totals=(s[counters]+negatives[counters]).add_prefix("total_")
    s=pd.concat([s,totals],axis=1)
    lat=latencies.groupby("policy").ms
    s["median_ms"]=lat.median()
    s["p95_ms"]=lat.quantile(.95)
    return s


def uncertainty(frame,cfg,policies):
    """Cluster resampling keeps paired models, repeated SNRs and words of a speaker together."""
    rng=np.random.default_rng(cfg["seed"]+347)
    rows=[]
    for condition in ["pooled",*map(str,cfg["snrs"])]:
        group=frame[~frame.tag.str.startswith("removed")].copy()
        if condition!="pooled":
            group=group[group.tag==condition]
        group["speaker"]=group.path.str.split("/").str[-1].str.split("_nohash_").str[0]
        clustered=group.groupby("speaker")
        counts=clustered.size().to_numpy()
        draws=rng.integers(len(counts),size=(2000,len(counts)))
        for name in policies:
            controls=["absolute"]
            if name.startswith(("D","E")):
                controls.append("C_matched" if name.endswith("matched") else "C")
            if name.startswith("early"):
                controls.append(name.replace("early","full"))
            for control in controls:
                values=clustered[name].sum().to_numpy()
                if control!="absolute":
                    values=values-clustered[control].sum().to_numpy()
                means=values[draws].sum(1)/counts[draws].sum(1)
                rows.append(dict(condition=condition,policy=name,reference=control,
                         estimate=values.sum()/counts.sum(),speakers=len(counts),
                         low=np.quantile(means,.025),high=np.quantile(means,.975)))
    return pd.DataFrame(rows)


def trace_summary(src: Path, cfg: dict, metrics: pd.DataFrame) -> pd.DataFrame:
    """Audit the primary verifier from slot endpoints alone, with no audio or model calls."""
    from types import SimpleNamespace
    from .bench import FRAME, match
    rows=[]
    for kind in ("full","early"):
        name=f"{kind}_{cfg['seed']}"
        trials=metrics[(metrics.policy==name)&(~metrics.removed)]
        for trial in trials.itertuples():
            tag=trial.condition
            logs=pd.read_csv(src/f"{tag}_{kind}.csv.gz")
            annotations=pd.read_csv(src/f"{tag}_annotations.csv.gz")
            truth=annotations[annotations.go].reset_index(drop=True)
            starts=[SimpleNamespace(start=t) for t in truth.start]
            ends=logs.end.to_numpy()
            # A two-pass rule cannot emit at an isolated endpoint, even with perfect scores.
            close=ends[1:][np.diff(ends)<=cfg["confirm_frames"]*FRAME]
            possible,_=match(starts,close,cfg["matching"])
            credited=logs[logs.word_index>=0]
            delays=(credited.end.to_numpy()-truth.loc[credited.word_index,"onset"].to_numpy())/16
            # Count the union of successive causal feature requests. Each primary starts
            # at the same frame across its partial requests. A retry has its own start.
            begin=ends-SIZE
            stop=np.where(logs.stop_ms>0,logs.trigger+16*logs.stop_ms,ends)
            previous=np.r_[0,stop[:-1]]
            frames=(stop-np.maximum(begin,previous))//FRAME
            if (frames<0).any() or frames.sum()!=trial.fft:
                raise ValueError(f"Cannot reconcile feature requests for {name} {tag}")
            overlap=logs.speech_overlap.to_numpy()
            rows.append(dict(policy=name,condition=tag,confirmable=len(possible),
                             passed_once=(logs.decision=="unconfirmed").sum(),
                             confirmed=(logs.decision=="wake").sum(),
                             retry_hits=(credited.state=="retry").sum(),
                             onset_median_ms=np.median(delays) if len(delays) else None,
                             onset_p95_ms=np.percentile(delays,95) if len(delays) else None,
                             fft_idle=0,fft_overlap=frames[overlap].sum(),
                             fft_unwanted=frames[~overlap].sum()))
    return pd.DataFrame(rows)


def generate(out: Path):
    src=out/"m6"
    dest=out/"summary"
    dest.mkdir(exist_ok=True)
    cfg=json.loads((out/"m5/frozen.json").read_text())["config"]
    metrics=pd.read_csv(src/"metrics.csv")
    trace_summary(src,cfg,metrics).to_csv(dest/"verifier_work.csv",index=False)
    latencies=pd.read_csv(src/"latency.csv.gz")
    spectral=dest/"spectral_latency.csv.gz"
    if spectral.exists():
        latencies=pd.concat([latencies,pd.read_csv(spectral)],ignore_index=True)
    stats=pooled(metrics,latencies)
    stats.to_csv(dest/"pooled.csv")
    words=pd.read_csv(src/"paired.csv.gz")
    uncertainty(words,cfg,stats.index).to_csv(dest/"intervals.csv",index=False)
    primary="full_"+str(cfg["seed"])
    actual=words[~words.tag.str.startswith("removed_")].copy()
    removed=words[words.tag.str.startswith("removed_")].copy()
    removed["tag"]=removed.tag.str.replace("removed_","",regex=False)
    paired=actual.merge(removed[["tag","id",primary]],on=["tag","id"],suffixes=("","_off"),validate="one_to_one")
    paired["both"]=paired[primary]*paired[primary+"_off"]
    paired["target_only"]=paired[primary]-paired.both
    paired.groupby(["tag","scene"])[[primary,primary+"_off","both","target_only"]].agg(
        ["size","sum"]).to_csv(dest/"counterfactual.csv")
    rows=[]
    for (cond,removed_flag),g in metrics[metrics.family=="spectral"].groupby(["condition","removed"]):
        g=g.set_index("policy")
        for name,q in g.iterrows():
            if name=="B":
                continue
            control="C_matched" if name.endswith("matched") else "C"
            for ref in set(["B",control]):
                saved=g.loc[ref].candidate_steps-q.candidate_steps
                paid=q.scan_steps+q.idle
                rows.append(dict(condition=cond,removed=removed_flag,policy=name,control=ref,
                                 candidate_saved=saved,overhead=paid,net_saved=saved-paid,
                                 break_even_bins=paid/SIZE,scans=q.scans,trigger_cost=q.steps-q.idle))
    pd.DataFrame(rows).sort_values(["removed","condition","policy","control"]).to_csv(dest/"break_even.csv",index=False)
    return stats
