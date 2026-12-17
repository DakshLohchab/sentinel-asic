"""Event accounting shared across model comparisons. Times are sample counts."""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax
from .bench import FRAME, FS, SIZE, Word, match
from ..metrics import interval


@dataclass
class Timeline:
    role: str
    condition: str
    samples: int
    words: list[Word]
    slots: np.ndarray  # trigger, end, retry
    logits: np.ndarray
    removed: bool=False

    @property
    def truth(self):
        return [] if self.removed else self.words

    @property
    def hours(self):
        return self.samples/FS/3600

    def evidence(self):
        z = self.logits.astype(float)
        return (softmax(z,axis=1)[:,0], z[:,0]-np.logaddexp(z[:,1],z[:,2]),
                z[:,0]-z[:,1:].max(1))


def suppress(slots, positive, cfg, confirmation=False, cooldown=True):
    """Return accepted row indices and a count of suppressed positives."""
    prev=last=-10**12
    output=[]
    suppressed=0
    for index in np.flatnonzero(positive):
        t=slots[index,1]
        confirmed=not confirmation or t-prev<=cfg["confirm_frames"]*FRAME
        prev=t
        if not confirmed:
            continue
        if cooldown and t-last<cfg["cooldown_frames"]*FRAME:
            suppressed+=1
        else:
            output.append(index)
            last=t
    return np.asarray(output,dtype=int),suppressed


def apply(tl: Timeline,policy: dict,cfg: dict,allow=None):
    p,score,gap=tl.evidence()
    pos=p>=policy["threshold"] if policy["rule"]=="probability" else (
        (score>=policy["threshold"]) & (gap>=policy["margin"]))
    if allow is not None:
        pos &= allow
    return suppress(tl.slots,pos,cfg,policy.get("confirmation",False),policy.get("cooldown",True))


def opportunity(tl: Timeline,cfg: dict) -> dict:
    ends=tl.slots[:,1]
    low,high=[int(FS*t) for t in cfg["matching"]]
    coverage=[]
    possible=0
    for w in tl.words:
        edges=ends[(ends>=w.start+low)&(ends<=w.start+high)]
        possible+=int(len(edges)>0)
        fractions=np.maximum(0,np.minimum(edges,w.end)-np.maximum(edges-SIZE,w.onset))/(w.end-w.onset)
        coverage.append(float(fractions.max(initial=0)))
    assigned,_=match(tl.words,ends,cfg["matching"])
    n=len(tl.words)
    return dict(possible=possible,one_to_one=len(assigned),opportunity=possible/n if n else None,
                unique_opportunity=len(assigned)/n if n else None,coverage=np.mean(coverage) if n else None)


def event_rows(tl: Timeline,indices: np.ndarray,cfg: dict) -> tuple[dict,list,dict]:
    times=tl.slots[indices,1]
    hits,extra=match(tl.truth,times,cfg["matching"])
    delays=[(times[j]-tl.truth[i].start)/16 for i,j in hits.items()]
    onset=[(times[j]-tl.truth[i].onset)/16 for i,j in hits.items()]
    before=sum(tl.slots[indices[j],0]<tl.truth[i].start for i,j in hits.items())
    paired,_=match(tl.words,times,cfg["matching"])
    lo,hi=interval(len(extra),tl.hours)
    tp=len(hits)
    n=len(tl.truth)
    result=dict(hours=tl.hours,keywords=n,hits=tp,misses=n-tp,false=len(extra),pre_insertion=int(before),
                recall=tp/n if n else None,precision=tp/len(times) if len(times) else None,
                f1=2*tp/(n+len(times)) if n else None,false_h=len(extra)/tl.hours,
                false_lo=lo,false_hi=hi,paired_wakes=len(paired) if tl.removed else None,
                median_ms=np.median(delays) if tp else None,p95_ms=np.percentile(delays,95) if tp else None,
                onset_median_ms=np.median(onset) if tp else None,onset_p95_ms=np.percentile(onset,95) if tp else None)
    return result,delays,{i:int(indices[j]) for i,j in hits.items()}


def gate_stats(stream,gate,tl,cfg):
    edges=np.array(gate.edges,dtype=int)
    at=edges-2*FRAME
    starts=set(w.start for w in stream.words)
    # Unmatched activation means its original candidate contains no annotated GO speech.
    valid=np.zeros(len(edges),bool)
    for w in tl.truth:
        end=edges+(64-gate.history)*FRAME
        valid|=(end>w.onset)&(end-SIZE<w.end)
    return dict(**stream.summary(),**opportunity(tl,cfg),triggers=len(edges),
                false_triggers=int((~valid).sum()),captures=gate.accepted,dropped=gate.dropped,
                retry=gate.retries,active_fraction=gate.active/gate.clock,
                chunk32=int((at%(FS*cfg["benchmark"]["chunk_seconds"])==0).sum()),
                insertion32=sum(int(v in starts) for v in at),
                rearm_timeouts=gate.detector.recoveries,ring_writes=stream.samples,
                ring_reads=gate.ring.reads)
