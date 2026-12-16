"""Causal prefix rejection. Positive interrupts remain full-verifier decisions."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .bench import Benchmark, FRAME, SIZE
from .gate import Schedule
from .capture import Buffer
from .scoring import Timeline, apply, gate_stats


def descriptor(x: np.ndarray) -> np.ndarray:
    return np.r_[x.mean(0),x.std(0)]


def fit_prefix(parts,cfg,spec,model,dest: Path):
    """Label training captures by GO overlap. No future data in score inputs."""
    config=deepcopy(cfg)
    config["benchmark"]["train_words"]=min(260,len(parts["train"].words[0]))
    features={t:[] for t in cfg["early_times"]}
    labels=[]
    for cond in cfg["snrs"]:
        stream=Benchmark(parts["train"],config,"train",str(cond))
        schedule=Schedule(cfg,prefix=True,**spec)
        buf=Buffer(model.family)
        current={}
        for packet in schedule.run(stream):
            if packet.retry:
                continue
            if packet.stage!=64:
                current[packet.stage]=descriptor(buf.update(packet))
            else:
                for step in features:
                    features[step].append(current[step])
                labels.append(int(any(w.go and w.onset<packet.end and w.end>packet.end-SIZE
                                      for w in stream.words)))
        print(f"Prefix training {cond}, {len(labels)} examples so far",flush=True)
    weights={}
    if len(set(labels))!=2:
        raise ValueError("Training prefixes need positive and negative examples")
    for step,values in features.items():
        x=np.stack(values).astype("d")
        mean=x.mean(0)
        std=x.std(0).clip(1e-4)
        net=LogisticRegression(C=.2,class_weight="balanced",max_iter=500).fit((x-mean)/std,labels)
        w=net.coef_[0]/std
        weights[str(step)]=np.r_[w,net.intercept_[0]-w@mean]
    np.savez(dest/"prefix.npz",**weights)
    return weights,np.bincount(labels).tolist()


def score_prefix(x,weights,step):
    vec=weights[str(step)]
    return float(descriptor(x)@vec[:-1]+vec[-1])


def paired_run(stream,cfg,spec,models,weights,cut=None):
    """With cut=None collect validation scores. On test, skipped stages never execute."""
    start=perf_counter()
    schedule=Schedule(cfg,prefix=True,**spec)
    net=next(iter(models.values()))
    ref=Buffer(net.family)
    early=Buffer(net.family)
    slots,progress=[],[]
    predictions={s:[] for s in models}
    stopped=[]
    attempts=[]
    prefix_calls=0
    primary_reads=extra_reads=0
    for packet in schedule.run(stream):
        if packet.stage!=64:
            if packet.stage==cfg["early_times"][0]:
                stopped_at=0
                progress=[]
            if not stopped_at:
                x=early.update(packet)
                extra_reads+=packet.audio.size
                score=score_prefix(x,weights,packet.stage)
                prefix_calls+=1
                progress.append((packet.stage,score))
                if cut is not None and score<cut:
                    stopped_at=packet.stage
            continue
        slots.append((packet.trigger,packet.end,packet.retry))
        primary_reads+=packet.audio.size
        x=ref.update(packet)
        for s,verifier in models.items():
            predictions[s].append(verifier.scores(x[None])[0])
        skipped=0 if packet.retry else stopped_at
        stopped.append(skipped)
        attempts.append([] if packet.retry else progress)
        if not skipped:
            extra_reads+=packet.audio.size
            y=early.update(packet)
            # Identical features imply identical frozen logits. Charge and execute the verifier.
            np.testing.assert_allclose(x,y,atol=2e-5,rtol=1e-5)
            for s,verifier in models.items():
                np.testing.assert_allclose(verifier.scores(y[None])[0],predictions[s][-1],atol=2e-5,rtol=1e-5)
    elapsed=perf_counter()-start
    clock=np.asarray(slots,dtype=np.int64).reshape(-1,3)
    timelines={s:Timeline(stream.role,stream.condition,stream.samples,stream.targets,clock,
                           np.asarray(z).reshape(-1,3),stream.removed) for s,z in predictions.items()}
    gate=gate_stats(stream,schedule,next(iter(timelines.values())),cfg)
    full=ref.stats(len(slots),net)
    limited=early.stats(len(slots)-np.count_nonzero(stopped),net)
    for stat,reads,count in [(full,primary_reads,0),(limited,extra_reads,prefix_calls)]:
        stat.update(ring_reads=reads,physical_harness_reads=schedule.ring.reads,prefix_calls=count,
                    prefix_macs=count*(len(weights[str(cfg["early_times"][0])])-1),
                    runtime_joint_s=elapsed)
    return timelines,np.asarray(stopped),attempts,gate,full,limited


def tune_prefix(parts,cfg,spec,net,weights,policy,dest):
    samples=[]
    for cond in [*cfg["snrs"],"negative"]:
        stream=Benchmark(parts["cal"],cfg,"cal",str(cond))
        lines,_,progress,*_=paired_run(stream,cfg,spec,{"primary":net},weights)
        line=lines["primary"]
        samples.append((line,np.array([min([s for _,s in row],default=np.inf) for row in progress])))
        print("Prefix calibration",cond,len(line.slots),flush=True)
    scores=np.concatenate([v for _,v in samples])
    cuts=np.r_[-1e9,np.quantile(scores[np.isfinite(scores)],np.linspace(0,1,101))]
    from .bench import match
    total=sum(len(line.truth) for line,_ in samples)
    rows=[]
    for cutoff in cuts:
        tp=fp=negative=skips=0
        for tl,low in samples:
            keep=low>=cutoff
            ids,_=apply(tl,policy,cfg,keep)
            matched,extra=match(tl.truth,tl.slots[ids,1],cfg["matching"])
            tp+=len(matched)
            skips+=int((~keep).sum())
            if tl.condition=="negative":
                negative=len(extra)/tl.hours
            else:
                fp+=len(extra)
        rows.append(dict(cutoff=cutoff,hits=tp,recall=tp/total,false=fp,negative_h=negative,skips=skips))
    table=pd.DataFrame(rows)
    table.to_csv(dest/"early_grid.csv",index=False)
    feasible=table[(table.recall>=rows[0]["recall"]-cfg["early_loss_pp"]/100)&
                   (table.negative_h<=cfg["false_limit"])]
    return float(feasible.sort_values(["skips","hits"],ascending=False).iloc[0].cutoff)
