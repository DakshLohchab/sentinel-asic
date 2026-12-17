"""Cross-check the immutable control, calibration clock and saved work ledgers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from sentinel.p11.audit import run
from sentinel.p11.bench import FRAME, SIZE
from sentinel.p11.calibration import sweep

ROOT=Path("results/phase1_1/full")


def test_independent_legacy_audit(tmp_path):
    evidence=run(tmp_path)
    assert evidence["opportunities"]==1652
    assert evidence["thresholds_equal"] and evidence["paired"]==[[769,1],[5,1235]]
    assert evidence["outcomes"]==dict(hit=1236,no_wake=387,busy=19,cooldown=29,no_timed_edge=339)
    assert evidence["negative"]["wakes"]==3489


def test_replay_threshold_inclusive_and_confirmation():
    t=np.array([10,12,20,44,48])
    p=np.array([.5,.5,.6,.8,.9])
    truth=np.array([10,40])
    result=sweep(t,p,np.array([.5,.8]),truth,0,10,10,5)
    assert result.tolist()==[[2,0],[1,0]]


def test_selection_is_locked():
    spec=json.loads((ROOT/"m5/frozen.json").read_text())
    table=pd.read_csv(ROOT/"m4/comparisons.csv")
    for seed,p in spec["operating"].items():
        subset=table[(table.seed==int(seed))&(table.point=="frozen")]
        assert len(subset)==1 and subset.negative_h.iloc[0]<=1
        assert subset.threshold.iloc[0]==pytest.approx(p["threshold"])


@pytest.mark.skipif(not (ROOT/"m6/metrics.csv").exists(),reason="Confirmation still running")
def test_work_ledger():
    df=pd.read_csv(ROOT/"m6/metrics.csv")
    for row in df.itertuples():
        if row.family=="spectral":
            assert row.steps==row.valid+row.unwanted+row.incomplete+row.idle
            assert row.steps==row.bins*SIZE+row.scan_steps+row.refresh*FRAME
            assert row.bins==row.exit4*4+row.exit8*8+row.exit16*16
            if not row.policy.startswith("D"):
                assert row.idle==0
            if row.policy.startswith("E"):
                assert row.scan_steps==int(row.policy[1])*4096*row.scans
                assert row.scans+row.fallback==row.captures
        else:
            assert row.fft==row.feature_frames
            assert row.mel_macs==row.fft*129*32
            assert row.prefix_macs==64*row.prefix_calls
            assert row.classifier_macs==112928*row.calls
            if row.policy.startswith("full"):
                assert row.prefix_calls==0
            assert row.calls+row.exit128+row.exit256+row.exit512<=row.captures+row.retry


@pytest.mark.skipif(not (ROOT/"m6/metrics.csv").exists(),reason="Confirmation still running")
def test_final_negative_and_traces():
    df=pd.read_csv(ROOT/"m6/metrics.csv")
    negatives=df[df.condition=="negative"]
    assert len(negatives)==15 and negatives.hours.eq(10).all()
    for path in ("full","early"):
        recorded=pd.read_csv(ROOT/f"m6/negative_{path}.csv.gz")
        row=negatives[negatives.policy==path+"_7319"].iloc[0]
        assert row.false==(recorded.decision=="wake").sum()
        assert row.suppressed==(recorded.decision=="suppressed").sum()
        assert (recorded.loc[recorded.stop_ms>0,"p_go"].isna()).all()


def test_causal_frame_attribution_and_confirmation_ceiling():
    from sentinel.p11.analysis import trace_summary
    cfg=json.loads((ROOT/"m5/frozen.json").read_text())["config"]
    metrics=pd.read_csv(ROOT/"m6/metrics.csv")
    work=trace_summary(ROOT/"m6",cfg,metrics)
    rows=work.merge(metrics[~metrics.removed],on=["condition","policy"],validate="one_to_one")
    assert len(rows)==12
    assert (rows.fft_idle+rows.fft_overlap+rows.fft_unwanted==rows.fft).all()
    assert (rows.confirmable<=rows.one_to_one).all()
    assert (rows.hits<=rows.confirmable).all()
    assert (rows.confirmed==rows.hits+rows.false).all()
    assert (rows.loc[rows.condition=="negative","fft_overlap"]==0).all()
