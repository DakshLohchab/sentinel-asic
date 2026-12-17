"""M6. Apply frozen policies. Independent CPU workers consume the same stimuli."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json
import multiprocessing
import wave
import numpy as np
import pandas as pd
import torch

from ..download import digest
from .bench import Benchmark, FS, FRAME, SIZE, match
from .scoring import event_rows, apply
from .early import paired_run
from .mining import load_finalists
from .models import R0_PATH
from .spectral import spectral_stream, make_policies


def _scores(tl,attempts,stops,ids,matched,cfg,policy):
    """Archive the primary path, including suppressed/failed decisions."""
    p,score,gap=tl.evidence()
    logits=tl.logits
    eligible=(score>=policy["threshold"])&(gap>=policy["margin"]) if policy["rule"]=="odds" else p>=policy["threshold"]
    emitted=set(ids)
    accepted={j:i for i,j in matched.items()}
    details=[]
    prior=last=-10**12
    for j,(trigger,end,retry) in enumerate(tl.slots):
        stop=stops[j]
        decision="reject"
        if stop:
            decision="early_reject"
        elif eligible[j]:
            if policy["confirmation"] and end-prior>cfg["confirm_frames"]*FRAME:
                decision="unconfirmed"
            elif end-last<cfg["cooldown_frames"]*FRAME:
                decision="suppressed"
            else:
                decision="wake"
                last=end
            prior=end
        assert (decision=="wake")== (j in emitted)
        prefixes={f"score_{t*16}":s for t,s in attempts[j]}
        overlap=any(w.onset<end and w.end>end-SIZE for w in tl.truth)
        details.append(dict(trigger=trigger,end=end,state="retry" if retry else "active",
            history_samples=trigger-(end-SIZE),**prefixes,stop_ms=stop*16,
            go_logit=None if stop else logits[j,0],runner=None if stop else 1+logits[j,1:].argmax(),
            runner_logit=None if stop else logits[j,1:].max(),p_go=None if stop else p[j],
            margin=None if stop else gap[j],score=None if stop else score[j],decision=decision,
            word_index=accepted.get(j,-1),speech_overlap=overlap))
    return pd.DataFrame(details)


def _negative_diversity(stream):
    paths={w.path for w in stream.words}
    seconds=0.
    for path in paths:
        filename=stream.data.root/path
        if filename.is_file():
            with wave.open(str(filename),"rb") as f:
                seconds+=f.getnframes()/f.getframerate()
        else:
            seconds+=1.
    return dict(unique_speech_s=seconds,unique_noise_s=sum(map(len,stream.data.noise.values()))/FS,
                repeats=len(stream.words)-len(paths))


def _confirm_one(job):
    family,split,out,frozen,condition,removed=job
    torch.set_num_threads(1)
    cfg=frozen["config"]
    root=out/"m6"
    tag=("removed_" if removed else "")+condition
    cache=root/".cache"/f"{family}_{tag}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    started=perf_counter()
    stream=Benchmark(split,cfg,"test",condition,removed)
    details={}
    lats={}
    if family=="spectral":
        rows,tl,_,hits=spectral_stream(stream,cfg,make_policies(frozen["goertzel"]))
        details={k:list(map(int,v)) for k,v in hits.items()}
    else:
        models=load_finalists(out)
        weights=dict(np.load(out/"m5/prefix.npz"))
        lines,stops,attempts,gate,control,limited=paired_run(stream,cfg,frozen["gate"],models,weights,frozen["early"])
        rows=[]
        for seed,tl in lines.items():
            policy=frozen["operating"][seed]
            normal_hits=set()
            for method,work in [("full",control),("early",limited)]:
                ids,suppressed=apply(tl,policy,cfg,stops==0 if method=="early" else None)
                scores,delays,matched=event_rows(tl,ids,cfg)
                if method=="full":
                    normal_hits=set(matched)
                method_id=method+"_"+seed
                details[method_id]=list(map(int,matched))
                lats[method_id]=list(map(float,delays))
                rows.append(dict(**{**gate,**work,**scores},policy=method_id,suppressed=suppressed,
                    lost=len(normal_hits-set(matched)),gained=len(set(matched)-normal_hits),
                    exit128=int((stops==8).sum()) if method=="early" else 0,
                    exit256=int((stops==16).sum()) if method=="early" else 0,
                    exit512=int((stops==32).sum()) if method=="early" else 0))
                if seed==str(cfg["seed"]):
                    logs=_scores(tl,attempts if method=="early" else [[] for _ in attempts],
                                  stops if method=="early" else np.zeros_like(stops),ids,matched,cfg,policy)
                    logs.to_csv(root/f"{tag}_{method}.csv.gz",index=False)
        pd.DataFrame([asdict(w) for w in stream.words]).to_csv(root/f"{tag}_annotations.csv.gz",index=False)
        if condition=="negative":
            (root/"sources.json").write_text(json.dumps(_negative_diversity(stream),indent=2))
    if removed:
        # Score the counterfactual against the same insertion clocks for a paired audit.
        if family=="verifier":
            for seed,tl in lines.items():
                for method in ("full","early"):
                    ids,_=apply(tl,frozen["operating"][seed],cfg,stops==0 if method=="early" else None)
                    pairs,_=match(tl.words,tl.slots[ids,1],cfg["matching"])
                    details[method+"_"+seed]=list(pairs)
    data=dict(rows=rows,matched=details,latency=lats,tag=tag,family=family)
    tmp=cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,default=lambda x:x.item(),allow_nan=False))
    tmp.replace(cache)
    print(f"Checkpoint {family} {tag} | {stream.samples/FS:.1f} monitored s | {perf_counter()-started:.1f} wall s",flush=True)
    return data


def run(parts,cfg,out: Path):
    frozen=json.loads((out/"m5/frozen.json").read_text())
    if (cfg!=frozen["config"] or digest(out/"partitions.json")!=frozen["partitions_sha"] or
        digest(out/"m5/prefix.npz")!=frozen["prefix_sha"] or digest(R0_PATH)!=frozen["r0_sha"] or
        json.loads((out/"m2/finalists.json").read_text())!=frozen["finalists"]):
        raise ValueError("Trial settings differ from the calibration lock")
    dest=out/"m6"
    (dest/".cache").mkdir(parents=True,exist_ok=True)
    jobs=[(family,parts["test"],out,frozen,str(cond),remove)
          for cond in [*cfg["snrs"],"negative"] for remove in ([False,True] if cond!="negative" else [False])
          for family in ["spectral","verifier"]]
    if cfg["benchmark"]["final_hours"]>=1:
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
            done=list(pool.map(_confirm_one,jobs))
    else:
        done=list(map(_confirm_one,jobs))
    frames=[]
    for trial in done:
        if trial["tag"]=="negative":
            continue
        labels=pd.read_csv(dest/f"{trial['tag']}_annotations.csv.gz")
        words=labels[labels.go].reset_index(drop=True).copy()
        words["tag"]=trial["tag"]
        words["id"]=np.arange(len(words))
        for name,matches in trial["matched"].items():
            if trial["family"]=="spectral" and trial["tag"].startswith("removed_"):
                continue  # raw counts available, no assignment map for this control
            words[name]=words.id.isin(matches).astype(int)
        frames.append(words)
    pd.concat(frames).groupby(["tag","id"],as_index=False).first().to_csv(dest/"paired.csv.gz",index=False)
    pd.DataFrame([(t["tag"],name,ms) for t in done for name,values in t["latency"].items()
                  for ms in values],columns=["tag","policy","ms"]).to_csv(dest/"latency.csv.gz",index=False)
    pd.DataFrame([dict(family=t["family"],**row) for t in done for row in t["rows"]]).to_csv(
        dest/"metrics.csv",index=False)
