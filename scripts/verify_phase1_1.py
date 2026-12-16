"""Check baseline Git blobs and measure a quiet minute, with no external dataset."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"

import numpy as np
import pandas as pd
import torch
from sentinel.config import settings
from sentinel.engine import simulate
from sentinel.learn import Model
from sentinel.p11.models import R0_PATH
from sentinel.p11.bench import FS,FRAME
from sentinel.p11.capture import run_stream
from sentinel.p11.mining import load_finalists
from sentinel.p11.spectral import spectral_stream,make_policies

SHA="93258e41108c445f0a3bc51470c04174aa5315db"


class Quiet:
    samples=60*FS
    words=[]
    targets=[]
    role="probe"
    condition="quiet"
    removed=False
    def __iter__(self):
        yield np.zeros(self.samples,np.float32)

    def summary(self):
        return {}


def verify():
    torch.set_num_threads(1)
    out=Path("results/phase1_1/full")
    rows=subprocess.check_output(["git","ls-tree","-r",SHA,"results","models","data/manifests",
                                  "scripts/run_phase1.py","sentinel","tests","config.yaml","requirements.txt"],
                                 text=True).splitlines()
    for line in rows:
        meta,path=line.split("\t")
        data=Path(path).read_bytes()
        actual=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if actual!=meta.split()[-1]:
            raise ValueError(f"Original file changed: {path}")
    print(f"Verified {len(rows)} original blobs against {SHA}")
    frozen=json.loads((out/"m5/frozen.json").read_text())
    cfg=frozen["config"]
    policies=make_policies({k:v for k,v in frozen["goertzel"].items() if "_" not in k})
    continuous,_=simulate(Quiet(),settings(),Model.load(R0_PATH),{"A":policies["B"]})
    work=continuous["A"]["work"]
    result=[["A",work["recurrences"],0,work["classifications"],0,0]]
    spectral,_,_,_=spectral_stream(Quiet(),cfg,policies)
    for row in spectral:
        result.append([row["policy"],row["steps"],0,row["calls"],row["triggers"],row["refresh"]])
    nets=load_finalists(out)
    for name,spec in [("new",frozen["gate"]),("rolling",dict(kind="rolling"))]:
        _,stats=run_stream(Quiet(),cfg,{"primary":nets[str(cfg["seed"])]},spec)
        result.append([name,stats["recurrences"],stats["fft"],stats["calls"],stats["triggers"],0])
    df=pd.DataFrame(result,columns=["policy","recurrences","fft","calls","triggers","refresh"])
    assert df.triggers.sum()==0
    assert df[df.policy.isin(["B","C","E1","E4","new"])][["recurrences","fft","calls"]].sum().sum()==0
    d=df[df.policy=="D"].iloc[0]
    assert d.recurrences==d.refresh*FRAME and d.calls==0
    print(df.to_string(index=False))
    df.to_csv(out/"idle_minute.csv",index=False)


if __name__=="__main__":
    verify()
