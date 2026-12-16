from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from sentinel.p11.bench import Benchmark,FS,Word,match,reserve,circular,tapered
from sentinel.p11.synthetic import fixtures
from sentinel.p11.calibration import curves
from sentinel.p11.scoring import Timeline,suppress
from sentinel.p11.models import MEL,frame_features


def fixture():
    c=yaml.safe_load(Path("configs/phase1_1.yaml").read_text())
    return c,fixtures(c)


def test_source_split():
    table=pd.DataFrame(dict(split=["train","validation","validation","test"],
                            speaker=["a","b","b","d"]))
    a=reserve(table)
    assert a[1]==a[2] and a[0]=="train"
    pd.testing.assert_series_equal(a,reserve(table.iloc[::-1]).sort_index())
    table.loc[0,"speaker"]="b"
    with pytest.raises(ValueError):
        reserve(table)


def test_bed_continuity_at_wrap():
    x=np.linspace(-.5,.5,10240)
    tape=circular(x)
    assert abs(tape[-1]-tape[0])<.001
    assert np.abs(np.diff(tape)).max()<.002


def test_pair_subtraction():
    c,parts=fixture()
    streams=[Benchmark(parts["dev"],c,"dev","10",r) for r in (False,True)]
    plus,minus=[np.concatenate(list(s)) for s in streams]
    assert streams[0].words==streams[1].words
    for w in streams[0].targets:
        plus[w.start:w.start+FS]-=tapered(parts["dev"].read(w.path,FS))
    np.testing.assert_allclose(plus,minus,atol=2e-7)


def test_overlap_endpoints_and_duplicates():
    words=[Word(t,t,t+FS,"go/x",True,"close","20",1.) for t in (0,FS)]
    assert match(words,[100,20000,20001,20002],[.2,1.95])==({0:1,1:2},[0,3])
    assert match(words,[3200,47200],[.2,1.95])==({0:0,1:1},[])


def test_calibration_refuses_test():
    cfg,_=fixture()
    with pytest.raises(ValueError,match="reserved"):
        curves([Timeline("test","clean",100,[],np.empty((0,3)),np.empty((0,3)))],cfg)


def test_confirmation_and_cooldown():
    cfg,_=fixture()
    x=np.zeros((4,3),int)
    x[:,1]=np.array([1,4,10,81])*256
    p=np.ones(4,bool)
    assert suppress(x,p,cfg)[0].tolist()==[0,3]
    assert suppress(x,p,cfg,True)[0].tolist()==[1]
    assert len(suppress(x,p,cfg,False,False)[0])==4


def test_mel_scale():
    np.testing.assert_allclose(MEL.sum(1),1.,atol=2e-7)
    x=np.random.default_rng(12).normal(size=256).astype("f")
    np.testing.assert_allclose(frame_features(2*x,"mel")-frame_features(x,"mel"),np.log(4),atol=1e-5)
