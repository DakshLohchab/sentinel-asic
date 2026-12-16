"""M3. Capture opportunities, logical feature reuse and classifier work."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from .bench import Benchmark, FRAME
from .gate import Schedule
from .models import frame_features, macs
from .mining import load_finalists
from .scoring import Timeline, gate_stats, event_rows, apply


class Buffer:
    """Retain overlapping feature frames across rolling, prefix or retry packets."""
    def __init__(self,family):
        self.family=family
        self.previous=np.zeros((0,32 if family=="mel" else 16),dtype="f")
        self.last=self.computed=self.reused=0

    def update(self,slot):
        end=slot.end//FRAME
        n=64 if slot.stage==64 else len(slot.audio)
        reuse=max(0,min(len(self.previous),self.last-(end-n)))
        if reuse+len(slot.audio)<n:
            raise RuntimeError("Missing raw frames")
        new=frame_features(slot.audio[-(n-reuse):],self.family) if n>reuse else self.previous[:0]
        self.previous=np.concatenate((self.previous[len(self.previous)-reuse:],new))
        self.last=end
        self.computed+=len(new)
        self.reused+=reuse
        return self.previous

    def stats(self,calls,model):
        mel=self.family=="mel"
        return dict(feature_frames=self.computed,reused=self.reused,
                    fft=self.computed if mel else 0,mel_macs=self.computed*32*129 if mel else 0,
                    recurrences=0 if mel else self.computed*FRAME*16,calls=calls,
                    classifier_macs=calls*macs(model.name),feature_reads=self.reused*len(self.previous.T),
                    feature_writes=self.computed*len(self.previous.T))


def run_stream(stream,cfg,models,spec):
    start=perf_counter()
    gate=Schedule(cfg,**spec)
    model=next(iter(models.values()))
    buf=Buffer(model.family)
    predictions={seed:[] for seed in models}
    windows=[]
    for slot in gate.run(stream):
        features=buf.update(slot)
        windows.append((slot.trigger,slot.end,slot.retry))
        for seed,net in models.items():
            predictions[seed].append(net.scores(features[None])[0])
    elapsed=perf_counter()-start
    times=np.asarray(windows,dtype=np.int64).reshape(-1,3)
    timelines={s:Timeline(stream.role,stream.condition,stream.samples,stream.targets,times,
                          np.asarray(v).reshape(-1,3),stream.removed) for s,v in predictions.items()}
    stats=gate_stats(stream,gate,next(iter(timelines.values())),cfg)
    stats.update(buf.stats(len(times),model))
    stats.update(runtime_s=elapsed)
    return timelines,stats


def run(parts: dict,cfg: dict,out: Path):
    dest=out/"m3"
    dest.mkdir(exist_ok=True)
    seed=str(cfg["seed"])
    net=load_finalists(out)[seed]
    paths={"legacy":dict(kind="legacy"),"rolling":dict(kind="rolling"),
           "single128":dict(kind="new",history=8,retry=False)}
    paths.update({f"retry{h*16}":dict(kind="new",history=h,retry=True) for h in cfg["history_frames"]})
    rows=[]
    for name,spec in paths.items():
        before=perf_counter()
        for condition in cfg["snrs"]:
            stream=Benchmark(parts["dev"],cfg,"dev",str(condition))
            timelines,stats=run_stream(stream,cfg,{seed:net},spec)
            tl=timelines[seed]
            ids,suppressed=apply(tl,dict(rule="probability",threshold=.41),cfg)
            metrics,_,_=event_rows(tl,ids,cfg)
            rows.append(dict(path=name,**{**stats,**metrics},suppressed=suppressed))
        print(f"{name} complete, elapsed {perf_counter()-before:.1f}s",flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(dest/"paths.csv",index=False)
    grouped=table.groupby("path")[["opportunity","unique_opportunity","coverage","active_fraction",
                                    "recall","false_h","fft","retry","dropped"]].mean()
    grouped.to_csv(dest/"means.csv")
    chosen=grouped.loc[[n for n in paths if n.startswith("retry")]].sort_values(
        ["opportunity","coverage"],ascending=False).index[0]
    print(grouped.to_string(),flush=True)
    (dest/"gate.json").write_text(json.dumps(paths[chosen],indent=2))
