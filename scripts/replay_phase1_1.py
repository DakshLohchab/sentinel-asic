"""Independently replay the five frozen spectral timelines to audit clock statistics."""
from pathlib import Path
import argparse
import os
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import pandas as pd
from sentinel.p11.bench import corpus,Benchmark
from sentinel.p11.spectral import spectral_stream,make_policies


def replay(out: Path):
    (out/"summary").mkdir(exist_ok=True)
    experiment=json.loads((out/"m5/frozen.json").read_text())
    split=corpus(out)["test"]
    cfg=experiment["config"]
    controls=make_policies(experiment["goertzel"])
    metrics=pd.read_csv(out/"m6/metrics.csv")
    records=[]
    for condition in map(str,cfg["snrs"]):
        stream=Benchmark(split,cfg,"test",condition)
        checks,tl,_,pairs=spectral_stream(stream,cfg,controls)
        rows=metrics[(metrics.condition==condition)&(~metrics.removed)].set_index("policy")
        for row in checks:
            name=row["policy"]
            for k in ("steps","idle","hits","false","misses","calls"):
                if rows.loc[name,k]!=row[k]:
                    raise ValueError(f"Replay differs for {condition} {name} {k}")
            for word_id,slot_id in pairs[name].items():
                word=tl.words[word_id]
                trigger,end,_=tl.slots[slot_id]
                records.append(dict(tag=condition,policy=name,id=word_id,trigger=trigger,end=end,
                    ms=(end-word.start)/16,onset_ms=(end-word.onset)/16))
        print("Replayed",condition,flush=True)
    pd.DataFrame(records).to_csv(out/"summary/spectral_latency.csv.gz",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results/phase1_1"))
    replay(parser.parse_args().output/"full")
