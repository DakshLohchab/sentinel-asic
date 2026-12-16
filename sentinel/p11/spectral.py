"""Independent R0 comparison. B/C/D/E share clocks, never candidate powers."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from ..config import settings
from ..dsp import Noise
from ..engine import Engine, Policy
from ..learn import Model
from ..metrics import _replay
from .models import BANK, R0_PATH
from .bench import Benchmark, FRAME, FS, SIZE
from .gate import Schedule
from .scoring import Timeline, event_rows, suppress, gate_stats

SHARED=Policy(.41,.75,.05)


class Orders:
    """D's background schedule and each E budget are charged independently."""
    def __init__(self,cfg,engines):
        self.cfg=cfg
        self.noise=Noise(BANK,settings()["noise"])
        self.engines=engines
        self.counters={name:Counter() for name in engines}
        self.extra={}

    def idle(self,k,frame,reset):
        if any(name.startswith("D") for name in self.engines):
            self.noise.refresh(frame,k,reset)

    def trigger(self,k,ring):
        for name,engine in self.engines.items():
            tag=name.split("_")[0]
            self.extra[name]=0
            count=self.counters[name]
            if tag=="D":
                engine.begin(self.noise.snapshot(k))
            elif tag.startswith("E"):
                budget=int(tag[1:])
                frames=ring.recent(budget,self.cfg["guard_frames"],require_bg=True)
                count["eligibility_reads"]+=budget
                if frames is None:
                    count["fallback"]+=1
                    engine.order=engine.static_order
                else:
                    count["scans"]+=1
                    count["history_reads"]+=frames.size
                    self.extra[name]=frames.size*len(BANK.coeff)
                    count["scan_steps"]+=self.extra[name]
                    engine.begin(BANK.powers(frames).mean(0))


def engines_for(policies):
    model=Model.load(R0_PATH)
    config=settings()
    engines={}
    for name,policy in policies.items():
        kind="D" if name.startswith("E") else name[0]
        engine=Engine(kind,BANK,model,config,policy)
        engine.static_order=engine.order.copy()
        engines[name]=engine
    return engines


def spectral_stream(stream,cfg,policies,collect=False):
    """Issue only requested bins on live paths. Forced traces are calibration only."""
    start=perf_counter()
    engines=engines_for(policies)
    orders=Orders(cfg,engines)
    gate=Schedule(cfg,"legacy",hooks=orders)
    clocks=[]
    answers={name:[] for name in engines}
    traces={name:[] for name in engines}
    increments={name:[] for name in engines}
    for slot in gate.run(stream):
        clocks.append((slot.trigger,slot.end,0))
        for name,engine in engines.items():
            before=engine.work.bin_frames
            answers[name].append(engine.infer(slot.audio.ravel()))
            cost=(engine.work.bin_frames-before)*FRAME
            increments[name].append((cost,orders.extra[name]))
            if collect:
                traces[name].append(engine.trace)
    runtime=perf_counter()-start
    slots=np.asarray(clocks,dtype=np.int64).reshape(-1,3)
    targets=stream.targets
    tl=Timeline(stream.role,stream.condition,stream.samples,targets,slots,np.empty((len(slots),3)),stream.removed)
    stats=gate_stats(stream,gate,tl,cfg)
    # Attribute costs after inference. A valid capture intersects the estimated speech interval.
    valid=np.zeros(len(slots),bool)
    for word in tl.truth:
        valid|=(slots[:,1]>word.onset)&(slots[:,1]-SIZE<word.end)
    rows=[]
    paired={}
    for name,engine in engines.items():
        ids,suppressed=suppress(slots,answers[name],cfg)
        scores,delays,matched=event_rows(tl,ids,cfg)
        paired[name]=matched
        extra=orders.counters[name]
        cost=np.asarray(increments[name],dtype=np.int64).reshape(-1,2)
        valid_work=int(cost[valid].sum())
        unwanted=int(cost[~valid].sum())
        incomplete=int(extra["scan_steps"]-cost[:,1].sum())
        refresh=orders.noise.refreshes if name.startswith("D") else 0
        idle=refresh*FRAME
        w=engine.work
        total=w.bin_frames*FRAME+extra["scan_steps"]+idle
        assert total==idle+valid_work+unwanted+incomplete
        rows.append(dict(**{**stats,**scores},policy=name,suppressed=suppressed,
                         candidates=w.candidates,bins=w.candidate_bins,mean_bins=w.candidate_bins/max(1,w.candidates),
                         refresh=refresh,idle=idle,valid=valid_work,unwanted=unwanted,incomplete=incomplete,
                         candidate_steps=w.bin_frames*FRAME,scan_steps=extra["scan_steps"],scans=extra["scans"],
                         fallback=extra["fallback"],steps=total,rate=total*FS/stream.samples,
                         rank_calls=w.rankings,calls=w.classifications,macs=w.classifications*engine.model.macs,
                         eligibility_reads=extra["eligibility_reads"],history_reads=extra["history_reads"],
                         raw_reads=w.candidates*SIZE+extra["history_reads"],candidate_reads=w.window_reads,
                         exit4=engine.exits[4],exit8=engine.exits[8],exit16=engine.exits[16],joint_runtime=runtime))
        rows[-1]["ring_reads"]=rows[-1]["raw_reads"]
    return rows,tl,traces,paired


def calibrate_orders(parts,cfg,dest: Path):
    """Tune only the final cut, retaining the same margin, masks and original clock."""
    names=["B","C","D"]+["E"+str(b) for b in cfg["budgets"]]
    grid=np.unique(np.r_[np.linspace(.01,.99,99),SHARED.threshold,.995,.999,1.])
    totals={n:np.zeros((len(grid),5)) for n in names}
    low,high=[round(t*FS) for t in cfg["matching"]]
    n=0
    for condition in [*cfg["snrs"],"negative"]:
        stream=Benchmark(parts["cal"],cfg,"cal",str(condition))
        _,tl,traces,_=spectral_stream(stream,cfg,{k:Policy(.5,2,-1) for k in names},True)
        truth=np.array([w.start for w in tl.truth],np.int64)
        n+=len(truth)
        for name in names:
            if not len(traces[name]):
                continue
            values=np.asarray(traces[name])
            counts=_replay(tl.slots[:,1],values[:,:,0],values[:,:,1],truth,grid,
                           SHARED.margin,SHARED.reject,cfg["cooldown_frames"]*FRAME,low,high)
            if condition=="negative":
                totals[name][:,3:]+=counts[:,1:]
            else:
                totals[name][:,:3]+=counts
        print("Goertzel validation",condition,len(traces["B"]),flush=True)
    target=totals["B"][np.where(grid==SHARED.threshold)[0][0],0]
    policies={}
    results=[]
    for name in names:
        options=pd.DataFrame(totals[name],columns=["hits","false","bins","negative","neg_bins"])
        options["threshold"]=grid
        options["recall"]=options.hits/n
        options["distance"]=(options.hits-target).abs()
        options["path"]=name
        results.append(options)
        best=options.sort_values(["distance","negative","false","bins"]).iloc[0]
        policies[name]=SHARED.threshold
        if name!="B":
            policies[name+"_matched"]=float(best.threshold)
    pd.concat(results).to_csv(dest/"goertzel_grid.csv",index=False)
    return policies


def make_policies(cuts):
    return {name:Policy(value,SHARED.margin,SHARED.reject) for name,value in cuts.items()}
