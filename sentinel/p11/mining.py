"""Training-only hard examples. No held-out failures or hidden target labels."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax
from ..activity import Collector, Detector
from ..config import settings
from ..data import mix, rms, shift
from ..download import digest
from .aligned import features, measure
from .bench import Benchmark, FRAME, FS, SIZE
from .models import Verifier, family, frame_features, train


def negatives(parts: dict,cfg: dict):
    training = parts["train"]
    legacy = settings()
    capture,gate = Collector(legacy["audio"]),Detector(legacy["detector"])
    stream = Benchmark(training,cfg,"train","negative",seconds=60*cfg["training"]["mining_minutes"])
    rng = np.random.default_rng(cfg["seed"]+35)
    for block in stream:
        for frame in block.reshape(-1,FRAME):
            candidate = capture.push(frame,gate.step(float(np.abs(frame).mean()))[0])
            if candidate:
                overlaps = [w for w in stream.words if w.onset<candidate.end and w.end>candidate.end-SIZE]
                yield candidate.audio,1 if overlaps else 2,"detector"
    near = [s for s in training.words[1] if s.split("/")[0] in {"no","down","zero"}]
    others = rng.permutation(training.words[1])
    for j in range(cfg["training"]["hard_count"]*4):
        w = near[rng.integers(len(near))] if j%3==0 else others[j%len(others)]
        x = training.read(w,SIZE)
        if j%3==0:
            yield x,1,"near"
        elif j%3==1:
            amount = int(rng.integers(FS//4,FS//2))
            yield shift(x,amount if j%2 else -amount),1,"partial"
        else:
            y = training.read(others[rng.integers(len(others))],SIZE)
            yield mix(x,y,3) if rms(y) else x,1,"competing"


def mine(parts: dict,cfg: dict,dest: Path) -> None:
    import torch
    torch.set_num_threads(1)
    start = perf_counter()
    selected = json.loads((dest/"selection.json").read_text())
    name = selected["model"]
    k = family(name)
    plain = Verifier.load(dest/f"{name}.pt")
    candidates,labels,sources = [],[],[]
    for x,y,source in negatives(parts,cfg):
        candidates.append(frame_features(x,k))
        labels.append(y)
        sources.append(source)
    scores = softmax(plain.scores(np.stack(candidates)),axis=1)[:,0]
    idx = np.argsort(-scores,kind="stable")[:cfg["training"]["hard_count"]]
    mining = pd.DataFrame(dict(source=sources,score=scores,selected=np.isin(np.arange(len(scores)),idx)))
    mining.groupby("source").agg(pool=("source","size"),selected=("selected","sum"),
                                mean=("score","mean"),maximum=("score","max")).to_csv(dest/"mining.csv")
    print(f"Scored {len(scores)} negatives in {perf_counter()-start:.1f}s",flush=True)
    dev = features(parts["dev"],cfg,False,(k,))
    base = features(parts["train"],cfg,True,(k,))
    clean = (base[0][k],base[1])
    extra = (np.concatenate((clean[0],np.stack(candidates)[idx])),
             np.concatenate((clean[1],np.array(labels)[idx])))
    models = {}
    for i,seed in enumerate(cfg["fit_seeds"]):
        tag = f"{name}_mined" if i==0 else f"{name}_{seed}"
        path = dest/f"{tag}.pt"
        net = train(name, extra if i==0 or use_mining else clean,(dev[0][k],dev[1]),
                    cfg["training"],seed,path,dest/"epochs.csv")
        result = measure(net,dev,tag,dest)
        if i==0:
            use_mining = bool(result["ap"] > selected["ap"])
            mined_ap = result["ap"]
            if not use_mining:
                result = selected
                path = dest/f"{name}.pt"
        models[str(seed)] = dict(path=path.name,sha256=digest(path),ap=result["ap"])
        print("Selected",name,seed,"mining",use_mining,result["ap"],flush=True)
    (dest/"finalists.json").write_text(json.dumps(dict(name=name,models=models,mining=use_mining,
        original_ap=selected["ap"],mined_ap=mined_ap),indent=2))


def load_finalists(dest: Path) -> dict[str,Verifier]:
    spec = json.loads((dest/"m2/finalists.json").read_text())
    models = {}
    for seed,row in spec["models"].items():
        path = dest/"m2"/row["path"]
        if digest(path)!=row["sha256"]:
            raise ValueError("Checkpoint fingerprint mismatch")
        models[seed] = Verifier.load(path)
    return models
