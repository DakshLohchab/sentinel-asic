"""M2. Aligned diagnostics use identical inputs and seeds across candidate families."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix
from ..data import augment, mix, rms, shift
from ..config import settings
from .bench import Split, SIZE, bounds
from .models import frame_features, train, Verifier, family, macs


def examples(data: Split,cfg: dict,training: bool):
    rng = np.random.default_rng(cfg["seed"]+int(training))
    spec = cfg["training"]
    params = settings()["train"]
    go,other = [rng.permutation(v) for v in data.words]
    if training:
        for i in range(spec["go_views"]):
            for name in go:
                x = data.read(name,SIZE)
                if i%2:
                    x = shift(x,1024-bounds(x)[0])
                if i:
                    x = augment(x,data,rng,params)[0]
                yield x,0,str(name),"aug"
        for j,name in enumerate(other[:spec["others"]]):
            x = data.read(name,SIZE)
            if j%2:
                x = shift(x,1024-bounds(x)[0])
            if j%4:
                x = augment(x,data,rng,params)[0]
            yield x,1,str(name),"aug"
        backgrounds = spec["background"]
    else:
        for names,label in [(go,0),(other[:6*len(go)],1)]:
            for name in names:
                x = data.read(name,SIZE)
                _,_,noise = data.sample_noise(rng,SIZE)
                for condition in cfg["snrs"]:
                    y = x if condition=="clean" else mix(x,noise,condition)
                    yield y,label,str(name),str(condition)
        backgrounds = len(go)*len(cfg["snrs"])
    for i in range(backgrounds):
        _,_,bed = data.sample_noise(rng,SIZE)
        yield bed*(0 if i%8==0 else 10**rng.uniform(-1.7,.1)),2,"background",str(cfg["snrs"][i%5])


def features(data: Split,cfg: dict,training: bool,kinds=("mel","goertzel")) -> tuple:
    start = perf_counter()
    batches = {k:[] for k in kinds}
    times = dict.fromkeys(kinds,0.)
    labels,paths,conditions = [],[],[]
    batch = []
    def flush():
        x = np.stack(batch)
        for k in batches:
            now = perf_counter()
            batches[k].append(frame_features(x,k).reshape(len(x),64,-1))
            times[k] += perf_counter()-now
        batch.clear()
    for x,y,path,snr in examples(data,cfg,training):
        batch.append(x)
        labels.append(y)
        paths.append(path)
        conditions.append(snr)
        if len(batch)==128:
            flush()
            if len(labels)%4096==0:
                print(f"Extracted {len(labels)} windows in {perf_counter()-start:.1f}s",flush=True)
    if batch:
        flush()
    return ({k:np.concatenate(v) for k,v in batches.items()},np.array(labels,dtype="int64"),
            np.array(paths),np.array(conditions),times)


def measure(verifier: Verifier, dev: tuple, tag: str, dest: Path) -> dict:
    x, y, paths, conditions, times = dev
    k = verifier.family
    start = perf_counter()
    probs = softmax(verifier.scores(x[k]),axis=1)
    runtime = perf_counter()-start
    pred = probs.argmax(1)
    precision,recall,th = precision_recall_curve(y==0,probs[:,0])
    pd.DataFrame(dict(threshold=th,precision=precision[:-1],recall=recall[:-1])).to_csv(
        dest/f"pr_{tag}.csv.gz",index=False)
    detail = pd.DataFrame(dict(word=[p.split("/")[0] for p in paths],label=y,condition=conditions,
                               predicted=pred,go=pred==0))
    detail.groupby(["word","label","condition"]).go.agg(["sum","size"]).to_csv(dest/f"words_{tag}.csv")
    rows=[]
    for c in ["pooled",*np.unique(conditions)]:
        mask = np.ones(len(y),bool) if c=="pooled" else conditions==c
        cm = confusion_matrix(y[mask],pred[mask],labels=[0,1,2])
        rows.append(dict(model=tag,condition=c,precision=cm[0,0]/max(1,cm[:,0].sum()),
                         recall=cm[0,0]/max(1,cm[0].sum()),
                         ap=average_precision_score(y[mask]==0,probs[mask,0]),cm=cm.tolist()))
    (dest/f"classes_{tag}.json").write_text(json.dumps(rows,indent=2))
    return dict(**rows[0],params=verifier.params,macs=macs(verifier.name),frames=64,
                fft=64 if k=="mel" else 0,mel_macs=64*32*129 if k=="mel" else 0,
                recurrences=SIZE*16 if k=="goertzel" else 0,
                feature_us=1e6*times[k]/len(y),inference_us=1e6*runtime/len(y),windows=len(y))


def compare(parts: dict,cfg: dict,dest: Path) -> None:
    import torch
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True,parents=True)
    log = dest/"epochs.csv"
    if not log.exists():
        log.write_text("name,epoch,loss,dev_ap,elapsed_s,best_epoch\n")
    dev = features(parts["dev"],cfg,False)
    train_set = features(parts["train"],cfg,True)
    summary = []
    for name in ["R0","R1","R2","R3","FINE","R4"]:
        k = family(name)
        net = Verifier("R0") if name=="R0" else train(
            name,(train_set[0][k],train_set[1]),(dev[0][k],dev[1]),cfg["training"],
            cfg["seed"],dest/f"{name}.pt",log)
        summary.append(measure(net,dev,name,dest))
        pd.DataFrame(summary).to_csv(dest/"aligned.csv",index=False)
        print(name,summary[-1]["ap"],flush=True)
    best = max(summary[1:],key=lambda row:row["ap"])
    (dest/"selection.json").write_text(json.dumps(best,indent=2))
