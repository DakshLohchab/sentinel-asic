"""Frame-clocked scheduling. No access to labels or spectral features."""
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np
from ..activity import Detector
from ..config import settings
from .bench import FRAME, SIZE


class FastSlow:
    """Two-envelope gate with bounded hold and recovery."""
    def __init__(self, cfg):
        self.cfg=cfg
        self.floor=self.fast=0.
        self.n=self.high=self.low=self.held=self.rest=self.recoveries=0

    def step(self,x: float) -> tuple[bool,bool,bool]:
        c=self.cfg
        self.n+=1
        self.fast+=c["fast"]*(x-self.fast)
        if self.n<=24 or self.rest:
            self.floor+=(1/self.n if self.n<=24 else .22)*(x-self.floor)
            self.rest=max(0,self.rest-1)
            return False,True,False
        threshold=c["ratio"]*self.floor+c["delta"]
        if self.held:
            self.held+=1
            self.low=self.low+1 if self.fast<threshold*.8 else 0
            if self.low>=c["release"]:
                self.held=self.low=0
            elif self.held>=c["timeout"]:
                self.held=self.low=0
                self.rest=c["recovery"]
                self.recoveries+=1
                return False,False,True
            return False,False,False
        self.high=self.high+1 if self.fast>threshold else 0
        if self.high>=2:
            self.held,self.high=1,0
            return True,False,False
        if self.high==0:
            self.floor+=c["slow"]*(x-self.floor)
            return False,True,False
        return False,False,False


@dataclass
class Slot:
    trigger: int
    end: int
    retry: bool
    history: int
    audio: np.ndarray
    stage: int=64


class History:
    """Fixed raw ring with a parallel eligibility bit per frame."""
    def __init__(self,n=64):
        self.x=np.zeros((n,FRAME),np.float32)
        self.bg=np.zeros(n,bool)
        self.i=0
        self.reads=0

    def add(self,frame: np.ndarray,eligible: bool):
        self.x[self.i]=frame
        self.bg[self.i]=eligible
        self.i=(self.i+1)%len(self.x)

    def recent(self,n: int,guard=0,require_bg=False) -> np.ndarray | None:
        if n+guard>len(self.x):
            raise ValueError("History exceeds ring capacity")
        ids=np.arange(self.i-guard-n,self.i-guard)%len(self.x)
        if require_bg and not self.bg[ids].all():
            return None
        self.reads+=n*FRAME
        return self.x[ids]


class Schedule:
    """One pending primary and at most one retry. Optional hooks implement B–E."""
    def __init__(self,cfg: dict,kind="new",history=8,retry=True,prefix=False,hooks=None):
        self.cfg,self.kind=cfg,kind
        self.history=4 if kind=="legacy" else history
        self.retry=retry and kind=="new"
        self.prefix,self.hooks=prefix,hooks
        self.ring=History()
        self.detector=Detector(settings()["detector"]) if kind=="legacy" else FastSlow(cfg["gate"])
        self.clock=self.busy=self.dropped=self.retries=self.active=self.accepted=0
        self.edges=[]
        self.trigger=0
        self.is_retry=self.late=False
        self.pending=0

    def run(self,blocks: Iterable[np.ndarray]) -> Iterator[Slot]:
        for block in blocks:
            for frame in block.reshape(-1,FRAME):
                self.clock+=1
                k=self.clock
                if self.kind=="rolling":
                    self.ring.add(frame,False)
                    self.active+=1
                    if k>=64 and (k-64)%8==0:
                        yield Slot((k-64)*FRAME,k*FRAME,False,0,self.ring.recent(64 if k==64 else 8))
                    continue
                level=float(np.abs(frame).sum()/FRAME)
                edge,bg,reset=self.detector.step(level)
                idle=not self.pending
                self.ring.add(frame,bg and idle and not edge)
                if self.hooks is not None and idle and bg and not edge:
                    self.hooks.idle(k,frame,reset)
                if edge:
                    self.edges.append(k*FRAME)
                    if not idle:
                        self.dropped+=1
                        self.late=True
                    else:
                        self.trigger=k
                        self.pending=k+64-self.history
                        self.accepted+=1
                        self.late=self.is_retry=False
                        if self.hooks is not None:
                            self.hooks.trigger(k,self.ring)
                if not self.pending:
                    continue
                self.active+=1
                elapsed=k-self.trigger
                if self.prefix and not self.is_retry and elapsed in self.cfg["early_times"]:
                    yield Slot(self.trigger*FRAME,k*FRAME,False,self.history,
                               self.ring.recent(self.history+elapsed),elapsed)
                if k==self.pending:
                    yield Slot(self.trigger*FRAME,k*FRAME,self.is_retry,self.history,self.ring.recent(64))
                    # Late activity or a second edge suggests a cut-off syllable.
                    if self.retry and not self.is_retry and (self.late or
                            level>1.25*self.detector.floor+self.cfg["gate"]["delta"]):
                        self.pending+=self.cfg["retry_frames"]
                        self.is_retry=True
                        self.retries+=1
                    else:
                        self.pending=0


def overlap(words, trigger_end: int, width: int=SIZE) -> float:
    """Maximum annotated speech coverage. Evaluation only."""
    return max((max(0,min(w.end,trigger_end)-max(w.onset,trigger_end-width))/(w.end-w.onset)
                for w in words if w.go),default=0.)
