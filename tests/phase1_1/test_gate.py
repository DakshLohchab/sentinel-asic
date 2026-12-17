from pathlib import Path
import numpy as np
import pytest
import yaml

from sentinel.p11.bench import FRAME
from sentinel.p11.gate import History,Schedule,FastSlow
from sentinel.p11.models import Verifier,BANK
from sentinel.p11.capture import run_stream,Buffer
from sentinel.p11.spectral import Orders,engines_for,SHARED
from sentinel.p11.scoring import Timeline
from sentinel.p11.early import paired_run
from sentinel.p11.synthetic import fixtures

CFG=yaml.safe_load(Path("configs/phase1_1.yaml").read_text())


class Stream:
    role="cal"
    condition="clean"
    removed=False
    targets=[]
    words=[]
    def __init__(self,x):
        self.x=x
        self.samples=x.size

    def __iter__(self):
        yield self.x

    def summary(self):
        return {}


def test_ring_guard_and_wrap():
    r=History()
    for k in range(100):
        r.add(np.full(FRAME,k),k!=87)
    assert r.recent(4,8,True)[:,0].tolist()==[88,89,90,91]
    assert r.recent(5,8,True) is None
    assert r.reads==4*FRAME


def test_quiet_no_spectral_calls(monkeypatch):
    def fail(*a,**kw):
        raise AssertionError("Nonzero idle work")
    net=Verifier("R0")
    monkeypatch.setattr(net,"scores",fail)
    monkeypatch.setattr(BANK,"powers",fail)
    monkeypatch.setattr("sentinel.p11.capture.frame_features",fail)
    _,stats=run_stream(Stream(np.zeros(500*256,"f")),CFG,{"x":net},{})
    assert stats["fft"]==stats["calls"]==stats["mel_macs"]==stats["recurrences"]==0
    assert stats["ring_writes"]==500*256


def test_online_timing_retry_and_busy():
    x=np.zeros((120,256),"f")
    x[30:40]=.4
    x[65:78]=.4
    g=Schedule(CFG,history=4,prefix=True)
    events=list(g.run([x]))
    assert [s.end//FRAME for s in events]==[40,48,64,92,108]
    assert g.dropped==g.retries==1
    np.testing.assert_array_equal(events[-2].audio,x[28:92])
    np.testing.assert_array_equal(events[-1].audio,x[44:108])
    for s in events:
        np.testing.assert_array_equal(s.audio,x[s.end//FRAME-len(s.audio):s.end//FRAME])
    trimmed=list(Schedule(CFG,history=4,prefix=True).run([x[:48]]))
    for old,new in zip(trimmed,events):
        np.testing.assert_array_equal(old.audio,new.audio)


def test_recovery_and_no_repeat():
    d=FastSlow(CFG["gate"])
    for _ in range(30):
        d.step(.001)
    count=sum(d.step(.1)[0] for _ in range(150))
    assert count==1 and d.recoveries==1 and d.floor>.09


@pytest.mark.parametrize("budget",[1,4])
def test_scan_accounting_and_cache_reuse(budget,monkeypatch):
    name=f"E{budget}"
    networks=engines_for({name:SHARED})
    state=Orders(CFG,networks)
    ring=History()
    actual=[]
    original=BANK.powers
    def meter(x,ids=None):
        actual.append((x.size, list(range(16)) if ids is None else list(ids)))
        return original(x,ids)
    monkeypatch.setattr(BANK,"powers",meter)
    state.trigger(1,ring)
    assert not actual and state.counters[name]["fallback"]==1
    for _ in range(40):
        ring.add(np.zeros(FRAME),True)
    state.trigger(41,ring)
    networks[name].infer(np.zeros(64*FRAME,"f"))
    assert state.extra[name]==budget*4096
    new=[i for _,ids in actual[1:] for i in ids]
    assert len(new)==len(set(new))
    assert sum(n*len(ids) for n,ids in actual)==networks[name].work.bin_frames*FRAME+state.extra[name]
    assert networks[name].work.rankings==1


def test_prefix_saves_actual_work():
    x=np.zeros((110,FRAME),"f")
    x[30:45]=.2
    weights={str(t):np.zeros(33) for t in CFG["early_times"]}
    _,stop,trace,_,base,early=paired_run(Stream(x),CFG,dict(history=4),{"x":Verifier("R0")},weights,1.)
    assert stop.tolist()==[8] and trace==[[(8,0.)]]
    assert early["recurrences"]==12*4096 and base["recurrences"]==64*4096
    assert early["calls"]==0 and early["prefix_calls"]==1
